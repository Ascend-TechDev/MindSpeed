# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Exercise the CSA replay wrapper using real PyTorch reentrant checkpoint/autograd on CPU."""
import importlib.util
from functools import partial
from pathlib import Path
import sys
import unittest

import torch
from torch.utils.checkpoint import checkpoint


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The DeepSeek package __init__ eagerly imports Megatron and CANN attention ops.
_ROOT = Path(__file__).resolve().parents[5]
_REPLAY = load_source("_csa_replay_for_cpu_tests",
                      _ROOT / "mindspeed/core/tensor_parallel/csa_selection_replay.py")
_HARNESS = load_source("_csa_schedule_for_cpu_tests", Path(__file__).with_name("test_deepseek_v4_cp_overlap.py"))


def cpu_checkpoint(function, distribute_saved_activations, *args):
    """Use Megatron's call signature with torch's CPU implementation of reentrant checkpoint."""
    if distribute_saved_activations:
        raise ValueError("This CPU test does not split activations")
    return checkpoint(function, *args, use_reentrant=True)


replay_checkpoint = _REPLAY.checkpoint_index_replay_wrapper(cpu_checkpoint)


class SparseLayer(torch.nn.Module):
    """Train both the selected main values and a differentiable loss on selected Indexer scores."""

    def __init__(self):
        super().__init__()
        self.keys = torch.nn.Parameter(torch.tensor([[1., -2.], [-1., 1.], [2., 1.], [-2., 0.]]))
        self.values = torch.nn.Parameter(torch.tensor([1., 4., 2., -3.]))
        self.selections = []

    def select(self, query, keys, *, k):
        scores = query.detach() @ keys.detach().T
        indices = scores.topk(k, dim=-1).indices.to(torch.int32)
        self.selections.append(indices.tolist())
        return indices

    def forward(self, query):
        indices = _REPLAY.replay_csa_selection(self, self.select, query, self.keys, k=2).long()
        logits = (self.keys[indices] * query.unsqueeze(-2)).sum(-1)
        return (self.values[indices] * logits.softmax(-1)).sum(-1) + 0.2 * logits.square().mean(-1)


class TestCSAIndexReplay(unittest.TestCase):
    def test_cp_attention_replays_only_selection(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                h = _HARNESS.ScheduleHarness(self, fused=fused, loss=True)
                h.args.deepseek_v4_cp_index_replay = True
                h.subject.training = True
                h.subject._run_cp_attention.__globals__.update(
                    partial=partial, replay_csa_selection=_REPLAY.replay_csa_selection
                )
                # Preserve the harness's checks on collective ordering, and return real indices.
                check_topk = h._topk

                def topk(key):
                    check_topk(key)
                    return torch.tensor([0, 2], dtype=torch.int32)

                h._topk = topk

                def region(x):
                    h.run()
                    return x * h.inputs["cmp_sparse_indices"].sum()

                x = torch.tensor(3., requires_grad=True)
                replay_checkpoint(region, False, x).backward()
                self.assertEqual(h.events.count("topk"), 1)
                for event in ("launch_indexer", "launch_main", "query_weights", "smla"):
                    self.assertEqual(h.events.count(event), 2)
                self.assertEqual(x.grad.item(), 2.)

    def test_gradients_with_outstanding_microbatches_and_shared_layer(self):
        def run(checkpoint_fn):
            layer = SparseLayer()
            inputs = [torch.tensor([[1., 0.], [-1., 2.]], requires_grad=True),
                      torch.tensor([[0., -1.], [2., -3.]], requires_grad=True)]

            def region(x):
                # Reuse the same module twice within one checkpoint, with different support.
                return layer(x) + 0.5 * layer(-x)

            outputs = [checkpoint_fn(region, False, x) for x in inputs]
            # Finish the oldest microbatch first while the later activation is still live.
            for out in outputs:
                out.sum().backward()
            tensors = [*outputs, *(x.grad for x in inputs), layer.keys.grad, layer.values.grad]
            return layer.selections, tensors

        expected_indices, expected_tensors = run(cpu_checkpoint)
        actual_indices, actual_tensors = run(replay_checkpoint)
        self.assertEqual(len(expected_indices), 8)
        self.assertEqual(len(actual_indices), 4)
        self.assertEqual(actual_indices, expected_indices[:4])
        self.assertNotEqual(actual_indices[0], actual_indices[2])
        for actual, expected in zip(actual_tensors, expected_tensors):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_retain_graph_replays_twice(self):
        layer = SparseLayer()
        x = torch.tensor([[3., 1.]], requires_grad=True)
        out = replay_checkpoint(layer, False, x)
        out.sum().backward(retain_graph=True)
        first_grads = [v.grad.clone() for v in (x, layer.keys, layer.values)]
        out.sum().backward()
        self.assertEqual(len(layer.selections), 1)
        for first, var in zip(first_grads, (x, layer.keys, layer.values)):
            torch.testing.assert_close(var.grad, first * 2, rtol=0, atol=0)

    def test_nested_checkpoint_records_inner_and_outer_selections(self):
        def run(checkpoint_fn):
            outer, inner = SparseLayer(), SparseLayer()
            x = torch.tensor([[-2., 1.]], requires_grad=True)

            def region(tensor):
                return outer(-tensor) + checkpoint_fn(inner, False, tensor)

            out = checkpoint_fn(region, False, x)
            out.sum().backward()
            return (len(outer.selections), len(inner.selections)), (out, x.grad, inner.keys.grad, outer.keys.grad)

        regular_counts, regular = run(cpu_checkpoint)
        replay_counts, replayed = run(replay_checkpoint)
        self.assertEqual(regular_counts, (2, 3))
        self.assertEqual(replay_counts, (1, 1))
        for actual, expected in zip(replayed, regular):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_no_region_runs_select_even_under_no_grad(self):
        layer = SparseLayer()
        x = torch.tensor([[3., 1.]])
        with torch.no_grad():
            first = layer(x)
            second = layer(-x)
        self.assertEqual(len(layer.selections), 2)
        self.assertFalse(torch.equal(first, second))

    def test_failed_forward_does_not_leak_into_next_checkpoint(self):
        layer = SparseLayer()
        x = torch.tensor([[3., 1.]], requires_grad=True)

        def fail(tensor):
            layer(tensor)
            raise ValueError("failed forward")

        with self.assertRaisesRegex(ValueError, "failed forward"):
            replay_checkpoint(fail, False, x)
        replay_checkpoint(layer, False, -x).sum().backward()
        self.assertEqual(len(layer.selections), 2)
        self.assertNotEqual(layer.selections[0], layer.selections[1])

    def test_divergent_recompute_detected_without_consuming_other_regions(self):
        for change in ("different_owner", "extra_call", "missing_call"):
            with self.subTest(change=change):
                first, second = SparseLayer(), SparseLayer()
                x = torch.tensor([[1., -3.]], requires_grad=True)

                def divergent(tensor):
                    if not torch.is_grad_enabled():
                        return first(tensor)
                    if change == "different_owner":
                        return second(tensor)
                    if change == "extra_call":
                        return first(tensor) + second(tensor)
                    return tensor.sum(-1)

                valid = replay_checkpoint(second, False, -x)
                bad = replay_checkpoint(divergent, False, x)
                with self.assertRaises(RuntimeError):
                    bad.sum().backward()
                valid.sum().backward()
                self.assertEqual(len(second.selections), 1)


if __name__ == "__main__":
    unittest.main()

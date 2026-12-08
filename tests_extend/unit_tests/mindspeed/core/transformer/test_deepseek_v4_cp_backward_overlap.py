# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Check CSA backward collective routing and the schedule around local projection gradients."""
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests_extend.unit_tests.mindspeed.core.transformer.test_deepseek_v4_cp_static_csa_integration import (
    CP, ROOT, load_definitions,
)
from tests_extend.unit_tests.mindspeed.core.transformer.test_deepseek_v4_cp_index_replay import (
    _REPLAY, cpu_checkpoint, replay_checkpoint,
)


def _check_rs_parity(rank, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        ns = dict(torch=torch, dist=dist, dataclass=dataclass)
        load_definitions(CP / "_utils.py", ns, {"_get_cp_size_and_rank"})
        load_definitions(CP / "_backward_overlap.py", ns)
        group = dist.group.WORLD
        # Four compact keys live in six wire slots, with a permutation and two padding rows.
        wire = torch.tensor([3, 0, 4, 1])
        for layout in ("TND", "BSND"):
            seq_dim = int(layout == "BSND")
            def pending(width):
                tail = (1, width) if layout == "TND" else (2, 1, width)
                return SimpleNamespace(local_for_backward=torch.empty((3, *tail), dtype=torch.bfloat16),
                                       cp_group=group, seq_dim=seq_dim, selected_indices=wire)
            main, index = pending(3), pending(2)
            for empty in (False, True):
                ids = ([0, 1] if not empty else []) if rank == 0 else [0, 2, 3]
                chosen = torch.tensor(ids, dtype=torch.long)
                alignment = SimpleNamespace(selected_global_indices=chosen)
                plan = ns["build_csa_backward_plan"](main, index, alignment)
                for iteration in (1, 2):
                    expected, handles = [], []
                    for p, launch, factor in ((main, plan.launch_main, 1.), (index, plan.launch_index, .37)):
                        # Synchronous reference differentiates the actual indexing sequence,
                        # then sums through all_reduce (independent of the scatter implementation).
                        rows = torch.zeros((6, *p.local_for_backward.shape[1:]), dtype=torch.bfloat16,
                                           requires_grad=True)
                        used = rows.index_select(0, wire).movedim(0, seq_dim).index_select(seq_dim, chosen)
                        if layout == "TND":
                            # Packed preparation may drop a singleton axis of the padded compressor input.
                            used = used.squeeze(1)
                        values = torch.arange(used.numel(), dtype=torch.float32).reshape(used.shape)
                        values = (values + rank + 1) * iteration * factor
                        local_contrib, = torch.autograd.grad(used, rows, values)
                        expected.append(local_contrib)
                        handles.append(launch(values))
                    for work, ref in zip(handles, expected):
                        dist.all_reduce(ref, group=group)
                        torch.testing.assert_close(work.wait(), ref.chunk(2)[rank], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class _Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_b = torch.nn.Linear(3, 4)
        self.weights_proj = torch.nn.Linear(3, 2)

    def forward_query_weights(self, hidden, q_lora, freqs, projection_parameters=None):
        def apply(layer, x):
            if projection_parameters is None:
                return layer(x)
            return F.linear(x, *projection_parameters[layer])
        q = apply(self.wq_b, q_lora).unflatten(-1, (2, 2))
        return q.tanh(), apply(self.weights_proj, hidden) * .25


def _check_fsdp_projection(rank, store_path):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    store = dist.FileStore(store_path, 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        ns = {"torch": torch}
        load_definitions(ROOT / "mindspeed/core/transformer/deepseek_v4/cp_query_projection.py", ns)
        make_projection = ns["CSAQueryProjectionBackward"].create_if_local
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(41)
        hidden = torch.randn(3, 2, 3)
        q_lora = torch.randn_like(hidden)
        reference = _Indexer()
        expected = reference.forward_query_weights(hidden, q_lora, None)
        sum(out.sum() for out in expected).backward()

        for child_name in ("wq_b", "weights_proj"):
            indexer = _Indexer()
            indexer.load_state_dict(reference.state_dict())
            child = getattr(indexer, child_name)
            fully_shard(child, mesh=mesh)
            assert isinstance(child.weight, DTensor)
            assert make_projection(indexer) is None
            # Even if prefetched, the child's own FSDP hooks must see the ordinary forward.
            child.unshard()
            assert make_projection(indexer) is None
            child.reshard()
            actual = indexer.forward_query_weights(hidden, q_lora, None)
            for out, ref in zip(actual, expected):
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
            sum(out.sum() for out in actual).backward()
            for value, ref in zip(indexer.parameters(), reference.parameters()):
                grad = value.grad.full_tensor() if isinstance(value.grad, DTensor) else value.grad
                torch.testing.assert_close(grad, ref.grad, rtol=0, atol=0)

        # Layer-level FSDP materializes the regular child parameters before the
        # attention forward. Only the still-sharded layout requires a fallback.
        indexer = _Indexer()
        fully_shard(indexer, mesh=mesh)
        assert make_projection(indexer) is None
        indexer.unshard()
        assert make_projection(indexer) is not None
        indexer.reshard()
    finally:
        dist.destroy_process_group()


def _run_fused(overlap_enabled, freeze_wq=False, checkpointed=False):
    events = []
    ns = dict(torch=torch, lru_cache=lru_cache, _CMP_MASK_MODE=3, _ORI_MASK_MODE=4,
              _ORI_WIN_LEFT=127, _ORI_WIN_RIGHT=0)
    load_definitions(CP / "ops/_stride_utils.py", ns)
    load_definitions(CP / "ops/npu_sparse_flash_mla.py", ns, {
        "_SparseFlashMlaWithIndexerLossFunction", "_get_q_heads_and_dim", "_get_kv_heads",
        "_infer_batch_size", "_infer_max_seqlen", "_optional_tensor", "_resolve_softmax_scale",
        "_resolve_cmp_mask_mode", "_compact_tnd_empty_batches", "_npu_sparse_flash_mla_with_indexer_loss",
    })
    load_definitions(ROOT / "mindspeed/core/transformer/deepseek_v4/cp_query_projection.py", ns)

    def attention_grad(q, dy, output, lse, *, ori_kv, cmp_kv, cmp_sparse_indices, **kwargs):
        events.append("sparse_grad")
        factor = 1 + cmp_sparse_indices.sum()
        return dy, torch.ones_like(ori_kv), torch.ones_like(cmp_kv) * factor, None, None, q.new_ones(1)

    def index_grad(q, key, weights, ids, *args, **kwargs):
        events.append("kl_grad")
        factor = 1 + ids.sum()
        return torch.ones_like(q) * factor, torch.ones_like(key) * factor, torch.ones_like(weights) * 5, q.new_ones(1)

    def launch(name, tensor):
        events.append("launch_"+name)
        def wait():
            events.append("wait_"+name)
            return tensor
        return SimpleNamespace(wait=wait)

    ns.update(
        _ensure_metadata=lambda *args: None,
        npu_sparse_flash_mla_forward=lambda q, cmp_sparse_indices, **kwargs: (
            q + cmp_sparse_indices.sum(dim=-1, keepdim=True), q.new_ones(1)),
        npu_sparse_flash_mla_grad=attention_grad,
        _load_indexer_loss_grad_op=lambda: SimpleNamespace(
            sparse_lightning_indexer_kl_loss_grad_metadata=lambda *args, **kwargs: None,
            sparse_lightning_indexer_kl_loss_grad=index_grad),
    )
    torch.manual_seed(79)
    module = _Indexer()
    if freeze_wq:
        module.wq_b.requires_grad_(False)
    x = torch.randn(3, 2, 3, requires_grad=True)
    low_rank = torch.randn_like(x, requires_grad=True)
    q = torch.randn(2, 3, 2, 2, requires_grad=True)
    main = torch.randn(2, 4, 1, 2, requires_grad=True)
    index = torch.randn_like(main, requires_grad=True)
    ori = main.detach().clone().requires_grad_()
    ns["_SparseFlashMlaWithIndexerLossFunction"].set_loss_scale(torch.tensor(3.0))
    selections = []

    def select(qi, weights, keys):
        if checkpointed:
            events.append("select")
        scores = torch.einsum("bshd,bkd->bshk", qi, keys[:, :, 0]).relu()
        return (scores * weights.unsqueeze(-1)).sum(2).topk(2).indices.int()

    def region(q, main, index, ori):
        projection = None
        if overlap_enabled and torch.is_grad_enabled():
            projection = ns["CSAQueryProjectionBackward"].create_if_local(module)
        if checkpointed:
            events.append("private_projection" if projection else "ordinary_projection")
        if projection is None:
            qi, weights = module.forward_query_weights(x.detach(), low_rank.detach(), None)
            extra = ()
        else:
            qi, weights = projection.forward(x, low_rank, None)
            plan = SimpleNamespace(launch_main=lambda grad: launch("main", grad),
                                   launch_index=lambda grad: launch("index", grad))
            extra = ((plan, projection), main, index, *projection.parameters)
        if qi.requires_grad:
            qi.register_hook(lambda grad: events.append("projection_q"))
        if weights.requires_grad:
            weights.register_hook(lambda grad: events.append("projection_w"))
        qi = qi.transpose(0, 1).contiguous()
        weights = weights.transpose(0, 1).contiguous().float()
        cmp_global, idx_global = main.clone(), index.clone()
        if cmp_global.requires_grad:
            cmp_global.register_hook(lambda grad: events.append("gather_main"))
            idx_global.register_hook(lambda grad: events.append("gather_index"))
        with torch.no_grad():
            if checkpointed and overlap_enabled:
                ids = _REPLAY.replay_csa_selection(module, select, qi, weights, idx_global)
                selections.append(ids)
            else:
                ids = select(qi, weights, idx_global)
        return ns["_npu_sparse_flash_mla_with_indexer_loss"](
            q, ori, cmp_global, ids.unsqueeze(2), qi, idx_global, weights,
            softmax_scale=.5, layout_q="BSND", layout_kv="BSND", loss_coeff=.7, backward_inputs=extra,
        )

    if checkpointed:
        checkpoint_fn = replay_checkpoint if overlap_enabled else cpu_checkpoint
        output = checkpoint_fn(region, False, q, main, index, ori)
    else:
        output = region(q, main, index, ori)
    grads = []
    params = [p for p in module.parameters() if p.requires_grad]
    for keep_graph in ((False,) if checkpointed else (True, False)):
        output.sum().backward(retain_graph=keep_graph)
        leaves = [main, index, q, ori, *params]
        grads.append(tuple(t.grad.clone() for t in leaves))
        for leaf in leaves:
            leaf.grad = None
        if x.grad is not None or low_rank.grad is not None:
            raise AssertionError("Indexer projections propagated a gradient to detached model inputs")
    return events, grads, output.detach(), selections


class TestCSABackwardOverlap(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_two_rank_fsdp_projection_layout_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(_check_fsdp_projection, args=(str(Path(tmp) / "store"),), nprocs=2)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_two_rank_padded_owner_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(_check_rs_parity, args=(str(Path(tmp) / "store"),), nprocs=2)

    def test_fused_backward_schedule_and_projection_gradients(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                _, ref, _, _ = _run_fused(False, frozen)
                events, actual, _, _ = _run_fused(True, frozen)
                self.assertEqual(events.count("sparse_grad"), 2)
                split = events.index("sparse_grad", 1)
                for run in (events[:split], events[split:]):
                    self.assertEqual(run[:4], ["sparse_grad", "launch_main", "kl_grad", "launch_index"])
                    self.assertCountEqual(run[4:-2], ["projection_w"] if frozen else ["projection_q", "projection_w"])
                    self.assertCountEqual(run[-2:], ["wait_main", "wait_index"])
                for observed, expected in zip(actual, ref):
                    for a, b in zip(observed, expected):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_reentrant_replay_and_backward_overlap(self):
        baseline, (reference,), expected_output, _ = _run_fused(False, checkpointed=True)
        events, (actual,), output, selections = _run_fused(True, checkpointed=True)
        self.assertEqual(baseline.count("select"), 2)
        self.assertEqual(events[:3], ["ordinary_projection", "select", "private_projection"])
        self.assertEqual(events.count("select"), 1)
        self.assertEqual(len(selections), 2)
        self.assertIs(selections[0], selections[1])
        self.assertEqual(events[3:7], ["sparse_grad", "launch_main", "kl_grad", "launch_index"])
        self.assertCountEqual(events[7:9], ["projection_q", "projection_w"])
        self.assertCountEqual(events[9:], ["wait_main", "wait_index"])
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
        for observed, expected in zip(actual, reference):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)

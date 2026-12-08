# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Exact tiled CSA selection, checked against an independent per-query oracle."""

import unittest
from unittest import mock

import torch

from tests_extend.unit_tests.mindspeed.core.transformer.test_deepseek_v4_cp_static_csa_integration import (
    production_namespace,
)


def reference_row(q, w, keys, starts, position, ratio, bounds, topk):
    begin, end = bounds
    ranked = []
    for compact_id, start in enumerate(starts):
        if begin <= position < end and begin <= start and start + ratio <= position + 1:
            score = sum(float(w[h]) * max(0., float(q[h].double().dot(keys[compact_id].double())))
                        for h in range(q.shape[0]))
            ranked.append((-score, compact_id))
    ranked.sort()
    ids = [index for _, index in ranked[:topk]]
    return ids + [-1] * (topk - len(ids))


class TestTiledIndexerTopK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.select = staticmethod(production_namespace()["build_deepseek_v4_dense_indexer_compact_indices"])

    def test_packed_tnd_matches_oracle_across_tiles_and_boundary_masks(self):
        # Unsorted blocks, padding, a block crossing samples, and queries outside the sequence.
        cu, starts = [0, 9, 20], [10, 2, 8, -1, 15, 0, 6, 9, 18]
        pos = [-1, 0, 3, 8, 9, 10, 14, 19, 20]
        rng = torch.Generator().manual_seed(21)
        q = torch.randint(-3, 4, (len(pos), 5, 7), generator=rng).float().requires_grad_()
        k = torch.randint(-2, 3, (len(starts), 1, 7), generator=rng).float()
        w = torch.randint(-2, 3, (len(pos), 5), generator=rng).float()
        for topk in (1, 3, 12):
            expected = [reference_row(q[i].detach(), w[i], k[:, 0], starts, p, 2,
                                      (0, 9) if p < 9 else (9, 20), topk)
                        for i, p in enumerate(pos)]
            for tile in (1, 4, len(starts) + 1):
                with self.subTest(topk=topk, tile=tile):
                    result = self.select(q, k, w, torch.tensor(pos), torch.tensor(starts), 2, cu, topk,
                                         query_chunk_size=3, head_chunk_size=2, key_chunk_size=tile)
                    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.int32))

    def test_bsnd_distinct_batches_global_offsets_and_ties(self):
        starts = [-1, 0, 2, 4, 6, 8, 10]
        local = [1, 5, 7, 11]
        positions = torch.tensor(local + [14 + p for p in local])
        q = torch.ones((4, 2, 3, 2), dtype=torch.bfloat16)
        w = torch.ones((4, 2, 3), dtype=torch.bfloat16)
        key = torch.zeros((2, 7, 1, 2), dtype=torch.bfloat16)
        key[1, :, 0, 0] = torch.arange(7)
        # Batch zero is all ties across key tiles; batch one orders keys in reverse.
        expected = [[reference_row(q[i,b], w[i,b], key[b,:,0], starts, p, 2, (0, 14), 4)
                     for i, p in enumerate(local)] for b in range(2)]
        for tile in (1, 3, 16):
            with self.subTest(tile=tile):
                out = self.select(q, key, w, positions, torch.tensor(starts), 2, [0, 14, 28], 4,
                                  query_chunk_size=2, head_chunk_size=2, layout="BSND", key_chunk_size=tile)
                torch.testing.assert_close(out, torch.tensor(expected, dtype=torch.int32))

    def test_empty_inputs_and_invalid_tile(self):
        q, k, w = torch.ones(3, 2, 1), torch.empty(0, 1, 1), torch.ones(3, 2)
        args = (q, k, w, torch.arange(3), torch.empty(0, dtype=torch.long), 2, [0, 6], 4)
        torch.testing.assert_close(self.select(*args, key_chunk_size=2),
                                   torch.full((3, 4), -1, dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "key_chunk_size"):
            self.select(*args, key_chunk_size=-1)
        empty = self.select(q[:0], k, w[:0], torch.arange(0), torch.arange(0), 2, [0, 6], 2,
                            key_chunk_size=1)
        self.assertEqual(tuple(empty.shape), (0, 2))

    def test_tiled_workspace_and_default_on_unique_scores(self):
        q, k, w = torch.ones(4, 2, 1), torch.arange(1, 12).reshape(11, 1, 1).float(), torch.ones(4, 2)
        args = (q.requires_grad_(), k, w, torch.arange(12, 16), torch.arange(11), 1, [0, 16], 4)
        expected = self.select(*args)
        torch.testing.assert_close(self.select(*args, key_chunk_size=0), expected)
        observed = []
        original = torch.matmul

        def track_matmul(q_tile, k_tile):
            observed.append((q_tile.shape[-3], q_tile.shape[-2], k_tile.shape[-1], torch.is_grad_enabled()))
            return original(q_tile, k_tile)

        with mock.patch.object(torch, "matmul", side_effect=track_matmul):
            result = self.select(*args, query_chunk_size=2, head_chunk_size=1, key_chunk_size=3)
        torch.testing.assert_close(result, expected)
        self.assertTrue(observed)
        self.assertTrue(all(queries <= 2 and heads == 1 and keys <= 3 and not grad
                            for queries, heads, keys, grad in observed))


if __name__ == "__main__":
    unittest.main()

# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""An asynchronous CP gather must keep its autograd edge through backend writes."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist

from tests_extend.unit_tests.mindspeed.core.transformer.test_deepseek_v4_cp_static_csa_integration import (
    CP,
    load_definitions,
)


def _check_async_gather(rank, store_path, rank_zero_ready):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        ns = {"torch": torch, "dist": dist}
        load_definitions(CP / "_utils.py", ns, {"_get_cp_size_and_rank"})
        load_definitions(CP / "_distributed.py", ns, {
            "_AllGatherCompressedKVAsync", "_AsyncCollectiveState", "_all_gather_async", "_reduce_scatter_first_dim",
        })
        local = torch.tensor([[float(rank)]], requires_grad=True)
        state = ns["_AsyncCollectiveState"]()
        # Ensure rank 0's returned autograd tensor exists before Gloo fills its slices.
        if rank == 1 and not rank_zero_ready.wait(30):
            raise RuntimeError("rank 0 did not launch its asynchronous all-gather")
        gathered = ns["_AllGatherCompressedKVAsync"].apply(local, dist.group.WORLD, state)
        if rank == 0:
            rank_zero_ready.set()
        state.wait()
        torch.testing.assert_close(gathered, torch.tensor([[0.], [1.]]))
        (gathered.sum() * (rank + 1)).backward()
        torch.testing.assert_close(local.grad, torch.tensor([[3.]]))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
class TestAsyncGatherAutograd(unittest.TestCase):
    def test_post_return_write_keeps_reduce_scatter_backward(self):
        ready = torch.multiprocessing.get_context("spawn").Event()
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(_check_async_gather, args=(str(Path(tmp) / "store"), ready), nprocs=2)

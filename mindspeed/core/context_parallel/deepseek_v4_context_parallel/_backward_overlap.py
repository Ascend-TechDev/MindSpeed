# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Route operator-facing CSA gradients to the owners of the compressed blocks."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ._utils import _get_cp_size_and_rank


@dataclass
class _PendingReduction:
    local_grad: torch.Tensor
    wire_grad: torch.Tensor
    work: object

    def wait(self):
        # Keep both buffers alive through the collective. Device work.wait()
        # orders the stream of the consumer against the communication stream.
        if self.work is not None:
            self.work.wait()
        return self.local_grad


class _CompressedGradRoute:
    def __init__(self, pending, rows):
        local = pending.local_for_backward
        if local is None:
            raise ValueError("CSA backward overlap requires the padded local AllGather input.")
        self.rows = rows
        self.local_shape = local.shape
        self.dtype = local.dtype
        self.seq_dim = pending.seq_dim
        self.group = pending.cp_group
        self.size, _ = _get_cp_size_and_rank(self.group)

    @torch.no_grad()
    def launch(self, aligned_grad):
        # Rebuild rank-major padded AllGather order, including remote rows and
        # ranks for which this Query shard used no blocks. Every rank participates.
        wire_shape = (self.size * self.local_shape[0], *self.local_shape[1:])
        wire_grad = self.rows.new_zeros(wire_shape, dtype=self.dtype)
        if aligned_grad is not None:
            seq_first = aligned_grad.movedim(self.seq_dim, 0)
            row_count = self.rows.numel()
            # Packed TND may have dropped a singleton batch or KV-head axis.
            operator_dims = tuple(d for d in seq_first.shape[1:] if d != 1)
            local_dims = tuple(d for d in self.local_shape[1:] if d != 1)
            if seq_first.shape[0] != row_count or operator_dims != local_dims:
                raise ValueError("CSA gradient shape must match the selected prefix and local block dimensions.")
            if row_count:
                values = seq_first.reshape(row_count, *self.local_shape[1:]).to(self.dtype)
                # SMLA/KL already summed contributions from this rank's Queries.
                # Alignment selects distinct compact rows; each has one wire slot.
                wire_grad.index_copy_(0, self.rows, values)
        if self.size == 1:
            return _PendingReduction(wire_grad, wire_grad, None)
        local_grad = wire_grad.new_empty(self.local_shape)
        if hasattr(dist, "reduce_scatter_tensor"):
            work = dist.reduce_scatter_tensor(
                local_grad, wire_grad, group=self.group, op=dist.ReduceOp.SUM, async_op=True,
            )
        else:
            work = dist.reduce_scatter(
                local_grad, list(wire_grad.chunk(self.size)), group=self.group, op=dist.ReduceOp.SUM, async_op=True,
            )
        return _PendingReduction(local_grad, wire_grad, work)


@dataclass(frozen=True)
class _CSABackwardPlan:
    main: _CompressedGradRoute
    index: _CompressedGradRoute

    def launch_main(self, gradient):
        return self.main.launch(gradient)

    def launch_index(self, gradient):
        return self.index.launch(gradient)


def build_csa_backward_plan(main_pending, index_pending, alignment):
    """Compose prefix-to-compact and compact-to-wire indices once per forward.

    The plan owns row maps and shape metadata only. Each backward, including a
    repeated backward on the same graph, creates independent reduction buffers.
    """
    selected = alignment.selected_global_indices
    main_rows = main_pending.selected_indices.index_select(0, selected)
    if index_pending.selected_indices is main_pending.selected_indices:
        index_rows = main_rows
    else:
        index_rows = index_pending.selected_indices.index_select(0, selected)
    return _CSABackwardPlan(
        main=_CompressedGradRoute(main_pending, main_rows),
        index=_CompressedGradRoute(index_pending, index_rows),
    )

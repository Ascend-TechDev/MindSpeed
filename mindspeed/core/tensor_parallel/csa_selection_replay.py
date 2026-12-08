# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Keep CSA selection indices for the lifetime of a Megatron tensor-parallel checkpoint."""

from contextvars import ContextVar
from functools import wraps


# Each invocation has its own cursor, including repeated backward(retain_graph=True).
# A nested checkpoint records the same indices in both regions, so the inner
# region created during the outer recomputation can replay its own backward.
_active_selections = ContextVar("deepseek_v4_active_selections", default=())


class _SelectionPass:
    def __init__(self, recorded):
        self.replaying = recorded is not None
        self.entries = recorded if self.replaying else []
        self.position = 0

    def read(self, owner):
        if self.position >= len(self.entries):
            raise RuntimeError("CSA replay encountered an extra selection in this checkpoint.")
        expected_owner, indices = self.entries[self.position]
        if expected_owner is not owner:
            raise RuntimeError("CSA selection order changed during checkpoint recomputation.")
        self.position += 1
        return indices


def checkpoint_index_replay_wrapper(checkpoint):
    """Bind the index record to the run_function retained by this checkpoint."""
    @wraps(checkpoint)
    def wrapper(function, distribute_saved_activations, *args):
        recorded = None

        @wraps(function)
        def run(*inputs, **kwargs):
            nonlocal recorded
            current = _SelectionPass(recorded)
            token = _active_selections.set((*_active_selections.get(), current))
            try:
                result = function(*inputs, **kwargs)
                if current.replaying:
                    if current.position != len(current.entries):
                        raise RuntimeError("CSA checkpoint recomputation skipped a recorded selection.")
                else:
                    recorded = tuple(current.entries)
                return result
            finally:
                _active_selections.reset(token)

        return checkpoint(run, distribute_saved_activations, *args)

    return wrapper


def replay_csa_selection(owner, select, *args, **kwargs):
    """Return the discrete indices from this checkpoint's original selection.

    The caller treats these indices as read-only. Projections, collectives and
    loss computations stay outside the selector and keep their autograd edges.
    """
    active = _active_selections.get()
    if not active:
        return select(*args, **kwargs)

    indices = None
    for current in active:
        if current.replaying:
            cached = current.read(owner)
            if indices is not None and cached is not indices:
                raise RuntimeError("Nested CSA checkpoints disagree on the recorded selection.")
            indices = cached
    if indices is None:
        indices = select(*args, **kwargs).detach()
    for current in active:
        if not current.replaying:
            current.entries.append((owner, indices))
    return indices

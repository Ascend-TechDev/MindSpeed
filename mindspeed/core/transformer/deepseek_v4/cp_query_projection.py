# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Run CSA Indexer query-projection gradients while the Indexer Key reduce-scatter is in flight."""

import torch


class CSAQueryProjectionBackward:
    """Own the two local projection graphs for one invocation of a CSA layer."""

    @classmethod
    def create_if_local(cls, indexer):
        from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
        from torch.distributed.tensor import DTensor

        for module in (indexer.wq_b, indexer.weights_proj):
            # An individually sharded projection owns its parameter all-gather
            # and gradient hooks. Do not capture its weights before module().
            if isinstance(module, (FSDPModule, FullyShardedDataParallel)):
                return None
            if isinstance(module.weight, DTensor) or isinstance(module.bias, DTensor):
                return None
        return cls(indexer)

    def __init__(self, indexer):
        self._indexer = indexer
        projections = (indexer.wq_b, indexer.weights_proj)
        # Separate leaves share the parameter storage. The nested VJP stops at
        # these leaves; the outer autograd Function returns each real parameter
        # gradient once, through its normal accumulation and distributed hooks.
        leaves = {}
        for module in projections:
            for param in (module.weight, module.bias):
                if param is not None and param not in leaves:
                    leaves[param] = param.detach().requires_grad_(param.requires_grad)
        self.parameters = tuple(param for param in leaves if param.requires_grad)
        self._trainable_leaves = tuple(leaves[param] for param in self.parameters)
        self._projection_parameters = {
            module: (leaves[module.weight], leaves.get(module.bias)) for module in projections
        }

    def forward(self, hidden_states, query_lora, freqs_cis):
        return self._indexer.forward_query_weights(
            hidden_states.detach(), query_lora.detach(), freqs_cis,
            projection_parameters=self._projection_parameters,
        )

    def backward(self, query_index, weights, d_query_index, d_weights):
        # Start at the exact operator inputs, so BSND transposes, packed TND
        # reshapes, weight casts, rotations and head scaling all keep their VJP.
        output_grads = ((query_index, d_query_index), (weights, d_weights))
        targets = [(out, grad) for out, grad in output_grads if out.requires_grad and grad is not None]
        if not targets or not self.parameters:
            return (None,) * len(self.parameters)
        outputs, gradients = zip(*targets)
        return torch.autograd.grad(
            outputs, self._trainable_leaves, gradients, retain_graph=True, allow_unused=True,
        )

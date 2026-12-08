# Copyright (c) 2025, Huawei Technologies Co., Ltd.  All rights reserved.

from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import is_megatron_training_available


def add_deepseek_v4_selection_args(group):
    # Older downstream CP features may also call this public registration hook.
    if '--deepseek-v4-cp-index-replay' in group._option_string_actions:
        return
    for name, description in (
        ('deepseek-v4-cp-static-csa', 'Use fixed BSND layout plans for the fused CSA Indexer.'),
        ('deepseek-v4-cp-index-replay', 'Reuse CSA Top-K indices during full activation recomputation.'),
        ('deepseek-v4-cp-backward-rs-overlap', 'Overlap compressed KV gradient reduce-scatters with CSA backward.'),
    ):
        option = group.add_mutually_exclusive_group()
        option.add_argument('--' + name, action='store_true', default=None,
                            help=description + ' Enabled automatically for compatible CSA configurations.')
        option.add_argument('--no-' + name, dest=name.replace('-', '_'), action='store_false', default=None,
                            help='Disable this CSA optimization.')
    group.add_argument(
        '--deepseek-v4-cp-indexer-key-chunk-size', type=int, default=0,
        help='Score this many compressed keys per tile in the unfused CSA Indexer (0 disables tiling).',
    )


def _uses_deepseek_v4_cp(args):
    return (getattr(args, 'context_parallel_algo', None) == 'deepseek_v4_cp_algo'
            and int(getattr(args, 'context_parallel_size', 1)) > 1)


def _has_csa_indexer(args):
    # The same guard builds the Indexer in DeepSeekV4SelfAttentionCP. The early
    # patch parser can expose --compress-ratios as strings rather than integers.
    ratios = getattr(args, 'compress_ratios', None)
    if isinstance(ratios, (int, str)):
        ratios = [ratios]
    return bool(getattr(args, 'enable_dsa_indexer', False)) and (
        ratios is None or any(str(ratio) == '4' for ratio in ratios)
    )


def _supports_index_replay(args):
    return (_uses_deepseek_v4_cp(args)
            and int(getattr(args, 'optimization_level', 2)) >= 2
            and getattr(args, 'recompute_granularity', None) == 'full'
            and not (getattr(args, 'fp8', None) or getattr(args, 'fp4', None)))


def validate_deepseek_v4_selection_args(args):
    cp = _uses_deepseek_v4_cp(args)
    active = cp and _has_csa_indexer(args)
    unquantized = not (getattr(args, 'fp8', None) or getattr(args, 'fp4', None))
    for name, supported, requirement in (
        ('deepseek_v4_cp_static_csa', cp and getattr(args, 'use_fused_lightning_indexer', False),
         '--use-fused-lightning-indexer'),
        ('deepseek_v4_cp_index_replay', _supports_index_replay(args),
         '--recompute-granularity full, --optimization-level >= 2 and a non-FP8/non-FP4 checkpoint'),
        ('deepseek_v4_cp_backward_rs_overlap',
         cp and unquantized and getattr(args, 'use_fused_lightning_indexer_loss', False),
         '--use-fused-lightning-indexer-loss and non-FP8/non-FP4 Indexer projections'),
    ):
        requested = getattr(args, name, None)
        if requested and not supported:
            raise ValueError(f"--{name.replace('_', '-')} requires deepseek_v4_cp_algo, CP > 1 and {requirement}.")
        if requested is None:
            requested = bool(active and supported)
            if name == 'deepseek_v4_cp_backward_rs_overlap':
                requested = requested and float(getattr(args, 'indexer_loss_coeff', 0.0) or 0.0) > 0
        setattr(args, name, requested)

    chunk_size = getattr(args, 'deepseek_v4_cp_indexer_key_chunk_size', 0)
    if chunk_size < 0:
        raise ValueError('--deepseek-v4-cp-indexer-key-chunk-size must be nonnegative.')
    if chunk_size and not cp:
        raise ValueError('CSA selection options require deepseek_v4_cp_algo and context parallel size > 1.')
    if chunk_size and getattr(args, 'use_fused_lightning_indexer', False):
        raise ValueError('--deepseek-v4-cp-indexer-key-chunk-size requires the unfused CSA Indexer.')


def _should_patch_index_replay(args):
    # Adaptor patch registration runs before training argument validation, with
    # a separate Namespace. Apply the same eligibility rules to the raw options.
    return (getattr(args, 'deepseek_v4_cp_index_replay', None) is not False
            and _supports_index_replay(args) and _has_csa_indexer(args))


def register_deepseek_v4_selection_patches(patch_manager, args):
    if _should_patch_index_replay(args):
        from mindspeed.core.tensor_parallel.csa_selection_replay import checkpoint_index_replay_wrapper
        patch_manager.register_patch('megatron.core.tensor_parallel.random.checkpoint', checkpoint_index_replay_wrapper)


class DeepSeekV4SelectionFeature(MindSpeedFeature):
    """Register CSA policy even when a downstream feature replaces the CP CLI and patches."""

    def __init__(self):
        super().__init__('deepseek-v4-cp-index-replay')

    def register_args(self, parser):
        add_deepseek_v4_selection_args(parser.add_argument_group('DeepSeek V4 CSA'))

    def validate_args(self, args):
        validate_deepseek_v4_selection_args(args)

    def is_need_apply(self, args):
        return _should_patch_index_replay(args)

    def register_patches(self, patch_manager, args):
        register_deepseek_v4_selection_patches(patch_manager, args)


class ContextParallelFeature(MindSpeedFeature):
    companion_features = (DeepSeekV4SelectionFeature,)

    def __init__(self):
        super().__init__('context-parallel-size')

    def is_need_apply(self, args):
        """Check the feature is need to apply."""
        return (
            self.optimization_level <= args.optimization_level and getattr(args, self.feature_name, 1)
        ) or self.default_patches

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--context-parallel-algo',
            type=str,
            default='megatron_cp_algo',
            choices=[
                'megatron_cp_algo',
                'hybrid_cp_algo',
                'hybrid_adaptive_cp_algo',
                'kvallgather_cp_algo',
                'deepseek_v4_cp_algo',
            ],
            help='context parallel algorithm',
        )
        group.add_argument('--cp-window-size', type=int, default=1)
        group.add_argument(
            '--attention-mask-type',
            type=str,
            default='causal',
            choices=['causal', 'general'],
            help='context parallel attention mask type',
        )
        group.add_argument(
            '--use-cp-send-recv-overlap', action='store_true', help='use this flag to enable cp send-recv-overlap.'
        )
        group.add_argument(
            "--use-fused-ring-attention-update", action='store_true', help="Use fused ring attention update."
        )
        group.add_argument("--megatron-cp-in-bnsd", action='store_true', help="Megatron CP in bnsd.")

    def validate_args(self, args):
        # ring context parallel
        if args.context_parallel_size > 1 and args.context_parallel_algo == 'megatron_cp_algo':
            if hasattr(args, 'seq_length') and args.seq_length % (2 * args.context_parallel_size) != 0:
                raise AssertionError("sequence length must be divisible by 2 * context_parallel_size")
            if getattr(args, 'position_embedding_type', None) == 'alibi':
                if not ((args.alibi_fusion_attn_type == 2) and (args.attention_mask_type == 'causal')):
                    raise AssertionError("megatron_cp_algo only support alibi type 2 and attention_mask_type causal")

            if not (args.cp_window_size >= 1 and args.cp_window_size < args.context_parallel_size):
                raise AssertionError(
                    'cp_window_size should in range [1, context_parallel_size) when using double_ring_attention.'
                )
            n_window, remainder = divmod(args.context_parallel_size, args.cp_window_size)
            if not (n_window >= 1 and remainder == 0):
                raise AssertionError(
                    'context parallel size must be divisible by cp_window_size when using double ring attention.'
                )
            args.use_flash_attn = True

        if args.context_parallel_size > 1 and getattr(args, 'position_embedding_type', None) == 'alibi':
            if args.context_parallel_algo != 'megatron_cp_algo':
                raise AssertionError("alibi only support megatron_cp_algo")

        # hybrid context parallel
        if args.context_parallel_size > 1 and args.context_parallel_algo == 'hybrid_cp_algo':
            if args.ulysses_degree_in_cp is None:
                raise AssertionError("--ulysses-degree-in-cp must be specified in hybrid_cp_algo")
            ring_degree, remainder = divmod(args.context_parallel_size, args.ulysses_degree_in_cp)
            if not (ring_degree > 1 and remainder == 0):
                raise AssertionError(
                    "--ulysses-degree-in-cp must be divisible by --context-parallel-size and "
                    "--ulysses-degree-in-cp divided by --context-parallel-size must be greater than 1"
                )
            args.ring_degree = ring_degree

            head, remainder = divmod(
                args.num_attention_heads, args.ulysses_degree_in_cp * args.tensor_model_parallel_size
            )
            if not (head >= 1 and remainder == 0):
                raise AssertionError(
                    "num_attention_heads must be divisible by ulysse-degree-in-cp * tensor_model_parallel_size in hybrid cp"
                )

            if hasattr(args, 'seq_length') and args.seq_length % (2 * args.context_parallel_size) != 0:
                raise AssertionError("sequence length must be divisible by 2 * context_parallel_size in hybrid cp")

            if not (args.cp_window_size >= 1 and args.cp_window_size < ring_degree):
                raise AssertionError(
                    'cp_window_size should be in range [1, ring_degree) when using double ring attention with hybrid context parallelism.'
                )
            n_window, remainder = divmod(ring_degree, args.cp_window_size)
            if not (n_window >= 1 and remainder == 0):
                raise AssertionError(
                    'ring_degree should be divisible by cp_window_size when using double ring with hybrid context parallelism.'
                )
            args.use_flash_attn = True

        # kvallgather context parallel
        if args.context_parallel_size > 1 and args.context_parallel_algo == 'kvallgather_cp_algo':
            if getattr(args, 'transformer_impl', 'transformer_engine') != 'transformer_engine':
                raise AssertionError('Only transformer engine supports kvallgather_cp_algo')

            if args.attention_mask_type != "causal":
                raise AssertionError("kvallgather_cp_algo only supports causal attention mask type")

            if not getattr(args, 'reset_attention_mask', False):
                if hasattr(args, 'seq_length') and args.seq_length % (2 * args.context_parallel_size) != 0:
                    raise AssertionError(
                        "sequence length must be divisible by 2 * context_parallel_size in kvallgather_cp_algo with SBHD format"
                    )
            else:
                if hasattr(args, 'seq_length') and args.seq_length % args.context_parallel_size != 0:
                    raise AssertionError(
                        "sequence length must be divisible by context_parallel_size in kvallgather_cp_algo with THD format"
                    )

        # DeepSeek V4 compressed-attention context parallel
        if args.context_parallel_size > 1 and args.context_parallel_algo == 'deepseek_v4_cp_algo':
            if args.attention_mask_type != "causal":
                raise AssertionError("deepseek_v4_cp_algo only supports causal attention mask type")
            if getattr(args, 'position_embedding_type', None) == 'alibi':
                raise AssertionError("deepseek_v4_cp_algo does not support alibi position embedding")
            if getattr(args, 'tp_2d', False):
                raise AssertionError("deepseek_v4_cp_algo does not support tp_2d")
            if hasattr(args, 'seq_length') and args.seq_length % args.context_parallel_size != 0:
                raise AssertionError(
                    "sequence length must be divisible by context_parallel_size in deepseek_v4_cp_algo"
                )
            args.use_flash_attn = True

    def register_patches(self, patch_manager, args):
        _use_cp = int(getattr(args, 'context_parallel_size', 1)) > 1
        _cp_algo = getattr(args, 'context_parallel_algo', 'megatron_cp_algo')
        _cp_expanded_by_2d_tp = getattr(args, 'tp_2d', False) and getattr(args, 'tp_y', 1) > 1
        _use_te = getattr(args, 'transformer_impl', 'transformer_engine') == 'transformer_engine'

        if _use_cp or (_cp_expanded_by_2d_tp and _cp_algo == 'megatron_cp_algo'):
            from mindspeed.core.context_parallel.adaptor import MindSpeedCPDotProductAttention
            from mindspeed.te.pytorch.attention.dot_product_attention.dot_product_attention import (
                MindSpeedTEDotProductAttention,
            )

            patch_manager.register_patch(
                'megatron.core.transformer.dot_product_attention.DotProductAttention', MindSpeedCPDotProductAttention
            )
            if _cp_algo in ['kvallgather_cp_algo', 'ulysses_cp_algo']:
                patch_manager.register_patch(
                    'megatron.core.extensions.transformer_engine.TEDotProductAttention', MindSpeedTEDotProductAttention
                )
            else:
                patch_manager.register_patch(
                    'megatron.core.extensions.transformer_engine.TEDotProductAttention', MindSpeedCPDotProductAttention
                )

            from mindspeed.core.context_parallel.adaptor import attention_init_wrapper
            from mindspeed.core.context_parallel.adaptor import multi_latent_attention_init_wrapper

            if not _use_te:
                patch_manager.register_patch(
                    'megatron.core.transformer.attention.Attention.__init__', attention_init_wrapper
                )
                patch_manager.register_patch(
                    'megatron.core.transformer.multi_latent_attention.MultiLatentAttention.__init__',
                    multi_latent_attention_init_wrapper,
                )

            from mindspeed.core.context_parallel.model_parallel_utils import (
                initialize_model_parallel_cp_wrapper,
                destroy_model_parallel_cp_wrapper,
                get_context_parallel_group_for_send_recv_overlap,
            )

            patch_manager.register_patch(
                'megatron.core.parallel_state.initialize_model_parallel', initialize_model_parallel_cp_wrapper
            )
            patch_manager.register_patch(
                'megatron.core.parallel_state.destroy_model_parallel', destroy_model_parallel_cp_wrapper
            )
            patch_manager.register_patch(
                'megatron.core.parallel_state.get_context_parallel_group_for_send_recv_overlap',
                get_context_parallel_group_for_send_recv_overlap,
            )

            megatron_training_available = is_megatron_training_available()
            if megatron_training_available:
                from mindspeed.core.context_parallel.get_batch_utils import get_batch_on_this_cp_rank

                patch_manager.register_patch(
                    'megatron.training.utils.get_batch_on_this_cp_rank', get_batch_on_this_cp_rank
                )

            from mindspeed.core.context_parallel.rotary_pos_embedding_utils import get_pos_emb_on_this_cp_rank

            patch_manager.register_patch(
                'megatron.core.models.common.embeddings.rotary_pos_embedding.get_pos_emb_on_this_cp_rank',
                get_pos_emb_on_this_cp_rank,
            )

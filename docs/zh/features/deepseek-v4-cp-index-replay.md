# DeepSeek-V4 CSA 的索引回放与反向通信掩盖

对于 `--context-parallel-algo deepseek_v4_cp_algo`、CP 大于 1 的 CSA 训练，可在现有命令中独立开启以下两项。两项默认关闭。

```sh
--deepseek-v4-cp-index-replay \
--deepseek-v4-cp-backward-rs-overlap
```

## 全层重算时复用索引

索引回放要求全层激活重算、CP feature 的优化级别至少为 2，使用非 FP8/FP4 的 Megatron checkpoint。每次 checkpoint 首次执行时按调用顺序记录各 CSA 层的整数索引；重算时复用同一组压缩块编号。Indexer 的投影、压缩、通信和主 Attention 仍使用当次计算的张量。64K 序列、CP8、MBS1、每个 rank 有 8192 个 Query、Top-K 1024 时，每次被记录的选择持有 32 MiB int32 索引。

## 反向时重叠两次 ReduceScatter

反向重叠使用非 FP8/FP4 投影和 `--use-fused-lightning-indexer-loss`，在有正 Indexer loss 系数的 CSA 训练反向中生效。BSND 和 packed TND 都使用该次前向实际选择的行号。MindSpeed-LLM 启动时需要使用已注册 MindSpeed CSA 参数的配套入口。

1. SparseFlashMlaGrad 产出主压缩 KV 的梯度后，将本 rank 的可见前缀映射回 AllGather 的原始槽位，其他槽位置零，发起异步 `ReduceScatter(SUM)`。
2. 执行 fused Indexer KL 反向。对 `dIndexKey` 使用已有的损失缩放和归一化，转换到本地 Key 类型，按同一规则发起第二次异步 `ReduceScatter(SUM)`。
3. 两个通信句柄保持有效。此时沿本次前向的计算图执行 Indexer 的 `wq_b`、`weights_proj` 参数反向，包含相应的旋转和布局变换。参数梯度通过原参数的 autograd 边交给训练框架。
4. 交付本地 Compressor 梯度前等待两个句柄。每个 rank 收到其持有块来自所有 Query rank 的梯度和。主 Attention 的 Q 投影仍由外层 autograd 调度。

在固定 BSND、64K、CP8、压缩比 4 时，每个 rank 持有 2048 个有效块，AllGather 的本地缓冲区含 2049 个槽位。每次 ReduceScatter 的输入有 16392 行，返回本地 2049 行；Indexer 与主 KV 各自沿用自己的末维。packed 样本按各自前缀还原，padding 行的梯度贡献为零。

非 fused 选择器可通过 `--deepseek-v4-cp-indexer-key-chunk-size 256` 对压缩 Key 做分块精确选择。索引回放也适用于这条选择路径。

## 验证

在 MindSpeed 根目录执行回归测试：

```sh
python -m unittest discover -s tests_extend/unit_tests/mindspeed/core/transformer -p 'test_deepseek_v4_cp_backward_overlap.py' -v
```

在目标 Ascend 机器用同一训练配置，仅切换反向重叠选项，比较每层主和 Indexer Compressor、Indexer 投影的梯度。在同一 rank、microbatch 的真正反向时间轴上，分别测量主 KV ReduceScatter 与 Indexer KL 反向、Indexer Key ReduceScatter 与本地 Indexer 投影反向的设备区间交集，再比较稳态 step 耗时。算法依据见 [HyScale §3.4.1](https://arxiv.org/html/2610.32057v3#S3.SS4.SSS1)。

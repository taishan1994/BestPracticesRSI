# Qwen4 HC 残差读取缓存策略筛选

在固定镜像的 Triton HC combine-and-normalize 内核中，对每路只读一次的 residual 加 eviction_policy="evict_first"。分支共享的 block、gate 和其余访存策略沿用原版。RTX PRO 6000 SE 单卡，HC count 4，每路宽度 2,048。六组 BF16 合成输入的 combine 和 normalize 结果均逐元素一致。每侧测 30 次交错 CUDA event，中位数如下。

| 行数 | 门控共享专家 | 原始耗时（µs） | 候选耗时（µs） | 耗时变化 |
| ---: | --- | ---: | ---: | ---: |
| 64 | 无 | 41.95 | 41.28 | -1.60% |
| 64 | 有 | 103.86 | 111.54 | +7.39% |
| 8,192 | 无 | 299.65 | 298.62 | -0.34% |
| 8,192 | 有 | 322.18 | 321.50 | -0.21% |
| 16,384 | 无 | 597.63 | 598.83 | +0.20% |
| 16,384 | 有 | 644.93 | 644.85 | -0.01% |

四个大形状的中位耗时变化为 -0.34% 到 +0.20%，方向混合。64 行门控共享专家场景增加 7.39%。本轮候选止于算子筛选，保留现有服务策略。下一个 GPU 作业在三组均达标的 Triton MoE 配置上采集纯解码画像。

- [算子结果 JSON](hc-combine-residual-evict-first.json) SHA256 2bcfc64010eeac0e5fa696cd6a50b7e97c32a3a05051f16ec559bd97b8d4e5d3。
- 原始记录 runs/hc-combine-residual-evict-first-20261207T225543Z-hQh0vg，含固定镜像源文件、补丁和 runner 副本。
- [前一轮 8-warps 筛选](hc-combine-warps8.md)。

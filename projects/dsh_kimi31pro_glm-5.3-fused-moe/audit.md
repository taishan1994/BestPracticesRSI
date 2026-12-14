# GLM-5.3 Fused MoE · 归档核对
2026-12-14 · 按当前归档核对，没有重跑 GPU。
## 逐轮核对
共 41 条记录。全档主测按候选编号列出，复测、不同实现、对照和局部测试保留在同轮证据中。
| 候选 | 主测（六档 Roofline 几何均值 · % ↑） | 证据说明 |
|---|---:|---|
| [R0](observability/iterations/r0-compact-routed-baseline.json) | — | 初始实现，停止筛选 |
| [R1](observability/iterations/r1-grouped-bucket-rejected.json) | — | 路由错误，计时作废 |
| [R2](observability/iterations/r2-supplement-audit.json) | — | 重写映射，未确认 |
| [R3](observability/iterations/r3-fp32-expert-route-layout-investigation.json) | — | 数值偏差，显存不足 |
| [R4](observability/iterations/r4-explicit-index-multishape-correct.json) | — | 开发差分通过 |
| [R5](observability/iterations/r5-supplement-source.json) | — | 差分通过，部分计时 |
| [R6](observability/iterations/r6-full-native-baseline-0686.json) | 6.86000 | [日志核对](runs/r6/benchmark.log) |
| [R7](observability/iterations/r7-full-native-baseline-0787.json) | 7.87000 | [日志核对](runs/r7/benchmark.log) |
| R8 | — | 无全档主测 |
| R9 | — | 无全档主测 |
| R10 | — | 无全档主测 |
| R11 | — | 无全档主测 |
| [R12](observability/iterations/r12-full-native-warp-down-0846.json) | 8.46000 | [日志核对](runs/r12/benchmark.log) |
| R13 | — | 无全档主测 |
| R14 | — | 无全档主测 |
| R15 | — | 无全档主测 |
| R16 | — | 无全档主测 |
| [R17](observability/iterations/r17-m8-native-0844-hot-bmm.json) | 8.44000 | [日志核对](runs/r17/benchmark.log) |
| R18 | — | 无全档主测 |
| R19 | — | 无全档主测 |
| [R20](observability/iterations/r20-selective-cutlass-r12-fallback-0850.json) | 8.50000 | [日志核对](runs/r20/benchmark.log) |
| R21 | — | 无全档主测 |
| [R22](observability/iterations/r22-contiguous-device-metadata-0852.json) | 8.52000 | [日志核对](runs/r22/benchmark.log) |
| [R23](observability/iterations/r23-remove-redundant-count-sum-0853.json) | 8.53000 | [日志核对](runs/r23/benchmark.log) |
| R24 | — | 无全档主测 |
| R25 | — | 无全档主测 |
| R26 | — | 无全档主测 |
| [R27](observability/iterations/r27-cutlass-n256-native-0847.json) | 8.47000 | [日志核对](runs/r27/benchmark.log) |
| R28 | — | 无全档主测 |
| R29 | — | 无全档主测 |
| R30 | — | 无全档主测 |

## R5 与 R6 的局部配对

[原始计时](runs/r6/paired-partial.log)中 A 为 R5，B 为 R6。每档分别取有效配对的中位数。T=4127 只接受了 1 对，T=8192 缺测。R6 计划稿中的配对数与日志不同，此处按日志统计。

| T | 有效配对数 | R5 中位延迟 (ms) | R6 中位延迟 (ms) |
|---:|---:|---:|---:|
| 1 | 3 | 1.615872 | 1.392800 |
| 512 | 3 | 27.784576 | 9.709952 |
| 1000 | 3 | 27.959711 | 10.043136 |
| 4096 | 3 | 56.292225 | 12.521408 |
| 4127 | 1 | 56.201344 | 12.601056 |

## 计时输出覆盖范围
从备份项目的日志和文本中提取以 shape 编号和 variant=solution 标识的逐档输出，以档位和数值序列去重。共 10 种序列，10 种有相同的证据序列，0 种是已收录输出的前缀。序列含中间快照、父版和复测，不能按序列数统计独立实验。
保留候选的 results.json 所列 SHA-256 均匹配。详细限制见项目 README 和逐轮记录。

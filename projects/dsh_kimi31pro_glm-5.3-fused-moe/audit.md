# GLM-5.3 Fused MoE · 归档核对
2026-12-14 · 按当前归档核对，没有重跑 GPU。
## 逐轮核对
共 41 条记录。全档主测按候选编号列出，复测、不同实现、对照和局部测试保留在同轮证据中。
| 候选 | 主测（六档 Roofline 几何均值 · % ↑） | 证据说明 |
|---|---:|---|
| R0 | — | 无全档主测 |
| R1 | — | 无全档主测 |
| R2 | — | 无全档主测 |
| R3 | — | 无全档主测 |
| R4 | — | 无全档主测 |
| R5 | — | 无全档主测 |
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

## 计时输出覆盖范围
从备份项目的日志和文本中提取以 shape 编号和 variant=solution 标识的逐档输出，以档位和数值序列去重。共 10 种序列，10 种有相同的证据序列，0 种是已收录输出的前缀。序列含中间快照、父版和复测，不能按序列数统计独立实验。
保留候选的 results.json 所列 SHA-256 均匹配。详细限制见项目 README 和逐轮记录。

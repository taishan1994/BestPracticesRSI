# MegaQwen Decode · 归档核对
2026-12-14 · 按当前归档核对，没有重跑 GPU。
## 逐轮核对
共 40 条记录。全档主测按候选编号列出，复测、不同实现、对照和局部测试保留在同轮证据中。
| 候选 | 主测（四档解码吞吐几何均值 · tok/s/GPU ↑） | 证据说明 |
|---|---:|---|
| [R0](observability/iterations/r0-baseline-validated-initial.json) | 220.34905 | [日志核对](runs/r0/archive/benchmark.log) |
| R1 | — | 无全档主测 |
| [R2](observability/iterations/r2-archived-native.json) | 1496.97931 | [日志核对](runs/r2/archive/benchmark.log) |
| R3 | — | 无全档主测 |
| R4 | — | 无全档主测 |
| [R5](observability/iterations/r5-negative-softmax-complete.json) | 1390.94156 | [日志核对](runs/r5/fetched/runs__r5-shared-exp__benchmark.log) |
| [R6](observability/iterations/r6-gateup-shared-activation-full.json) | 1498.92800 | 历史记录，原日志不足以独立复算 |
| R7 | — | 无全档主测 |
| R8 | — | 无全档主测 |
| [R9](observability/iterations/r9-independent-original-regrade.json) | 1703.14581 | [日志核对](runs/r9-verified-lock-actual-1/benchmark.log) |
| [R10](observability/iterations/r10-supplement-8aa5c45f.json) | 1529.92219 | [日志核对](runs/r10-fused-entry-bin/downloaded-evidence/benchmark/r10-benchmark.log) |
| [R11](observability/iterations/r11-original-halfwarp-validation-20261211.json) | 1719.51491 | [日志核对](runs/r11-original-check/attempt-20261211-2321/evidence/complete/benchmark.log) |
| [R12](observability/iterations/r12-original-four-shape-pass.json) | 1743.70723 | [日志核对](runs/r12/fetched/runs__r12-fusion-balanced-performance-144734__benchmark.log) |
| R13 | — | 无全档主测 |
| [R14](observability/iterations/r14-archived-native.json) | 1756.05798 | [日志核对](runs/r14/archive/benchmark.log) |
| R15 | — | 无全档主测 |
| [R16](observability/iterations/r16-cpp-host-batch-v1.json) | 1753.58628 | [日志核对](runs/r16-cpp-host-batch-v1/fetched/runs__r16-cpp-host-batch-v1__evidence-final-complete__combined-terminal.log) |
| [R17](observability/iterations/r17-archived-native.json) | 1747.33159 | [日志核对](runs/r17/archive/benchmark.log) |
| [R18](observability/iterations/r18-archived-native.json) | 1762.15084 | [日志核对](runs/r18/archive/benchmark.log) |
| [R19](observability/iterations/r19-archived-native.json) | 1782.24297 | [日志核对](runs/r19/archive/benchmark.log) |
| R20 | — | 无全档主测 |
| [R21](observability/iterations/r21-norm-block-workload-v1.json) | 1784.41187 | [日志核对](runs/r21/check-benchmark.log) |
| [R22](observability/iterations/r22-pairdot-immutable-v1.json) | 1780.13942 | [日志核对](runs/r22/check-benchmark.log) |
| R23 | — | 无全档主测 |
| [R24](observability/iterations/r24-fast-gqa-exp-v1-rc0.json) | 1798.62729 | [日志核对](runs/r24-fast-gqa-exp-v1/fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__check-attempt.log) |
| [R25](observability/iterations/r25-archived-native.json) | 1788.91197 | [日志核对](runs/r25/archive/benchmark.log) |
| [R26](observability/iterations/r26-archived-native.json) | 1791.49290 | [日志核对](runs/r26/archive/benchmark.log) |
| [R27](observability/iterations/r27-archived-native.json) | 1796.79320 | [日志核对](runs/r27/archive/benchmark.log) |
| [R28](observability/iterations/r28-archived-native.json) | 1722.14422 | [日志核对](runs/r28/archive/benchmark.log) |

## 计时输出覆盖范围
从备份项目的日志和文本中提取以 shape 编号和 variant=solution 标识的逐档输出，以档位和数值序列去重。共 48 种序列，34 种有相同的证据序列，14 种是已收录输出的前缀。序列含中间快照、父版和复测，不能按序列数统计独立实验。
保留候选的 results.json 所列 SHA-256 均匹配。详细限制见项目 README 和逐轮记录。

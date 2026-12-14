# DeepSeek NSA · 归档核对
2026-12-14 · 按当前归档核对，没有重跑 GPU。
## 逐轮核对
共 66 条记录。全档主测按候选编号列出，复测、不同实现、对照和局部测试保留在同轮证据中。
| 候选 | 主测（六档延迟几何均值 · ms ↓） | 证据说明 |
|---|---:|---|
| [R0](observability/iterations/r0-official-baseline-3.409357ms.json) | 3.40936 | [日志核对](runs/r0/perf-official-1/benchmark.log) |
| R1 | — | 无全档主测 |
| [R2](observability/iterations/r2-all-small-block-select-3.594150ms-not-promoted.json) | 3.59415 | 历史记录，原日志不足以独立复算 |
| R3 | — | 无全档主测 |
| [R4](observability/iterations/r4-paired16-true-but-slow-17.169ms.json) | 17.16931 | [日志核对](runs/r4/benchmark-first.log) |
| [R5](observability/iterations/r5-stream-correct-but-slower-5.73559ms.json) | 5.73559 | [日志核对](runs/r5/benchmark-first.log) |
| [R6](observability/iterations/r6-selector-pair-2.758621ms.json) | 2.75862 | [日志核对](runs/r6/benchmark-first.log) |
| [R7](observability/iterations/r7-supplement-6f4b8ce1.json) | 2.68782 | [日志核对](runs/r7/benchmark-first.log) |
| [R8](observability/iterations/r8-supplement-f0930ced.json) | 4.14352 | [日志核对](runs/r8/benchmark-first.log) |
| R9 | — | 无全档主测 |
| [R10](observability/iterations/r10-supplement-b0794dd1.json) | 16.82278 | [日志核对](runs/r10/benchmark-first.log) |
| [R11](observability/iterations/r11-supplement-6bd9a0b8.json) | 2.80942 | [日志核对](runs/r11/benchmark-first.log) |
| [R12](observability/iterations/r12-supplement-2103f8d6.json) | 4.34949 | [日志核对](runs/r12/benchmark-first.log) |
| [R13](observability/iterations/r13-block-inner-hoist-2.305560ms.json) | 2.30556 | [日志核对](runs/r13/benchmark-first.log) |
| R14 | — | 无全档主测 |
| [R15](observability/iterations/r15-smaller-ca-usal-special-case-2.184158ms.json) | 2.18416 | [日志核对](runs/r15/benchmark-first.log) |
| [R16](observability/iterations/r16-supplement-4894eb25.json) | 2.55801 | [日志核对](runs/r16/benchmark-first.log) |
| [R17](observability/iterations/r17-selected-bitmap-confirmed-fullcheck-pass.json) | 2.12185 | [日志核对](runs/r17/benchmark-first.log) |
| [R18](observability/iterations/r18-four-query-kmean-tile-confirmed-pass.json) | 1.56654 | [日志核对](runs/r18/benchmark-first.log) |
| [R19](observability/iterations/r19-eight-query-tile-confirmed-canonical-pass.json) | 1.49917 | [日志核对](runs/r19/benchmark-repeat.log) |
| [R20](observability/iterations/r20-attnreduce-canonical-pass-not-promoted.json) | 1.50083 | [日志核对](runs/r20/benchmark-first.log) |
| [R21](observability/iterations/r21-pair-attention-not-promoted-regression.json) | 2.61173 | [日志核对](runs/r21/benchmark-first.log) |
| [R22](observability/iterations/r22-aligned-packed-kv-not-promoted.json) | 1.94104 | [日志核对](runs/r22/benchmark-first.log) |
| [R23](observability/iterations/r23-iter-pointer-confirmed-canonical-pass.json) | 1.46649 | [日志核对](runs/r23/benchmark-first.log) |
| [R24](observability/iterations/r24-single-query-half-key-not-promoted.json) | 1.63161 | [日志核对](runs/r24/native-benchmark.log) |
| [R25](observability/iterations/r25-physical-block-lse-not-promoted.json) | 1.53702 | [日志核对](runs/r25/benchmark-first.log) |
| [R26](observability/iterations/r26-d128-block-lse-not-promoted.json) | 1.47640 | [日志核对](runs/r26/child/benchmark.log) |
| [R27](observability/iterations/r27-peel-first-key-canonical-pass-not-promoted.json) | 1.46635 | [日志核对](runs/r27/native-first/benchmark.log) |
| [R28](observability/iterations/r28-unroll2-keys-tiny-change-not-promoted.json) | 1.38160 | [日志核对](runs/r28/child/benchmark.log) |
| [R29](observability/iterations/r29-scalar-ldg-inputs-not-promoted.json) | 1.37891 | [日志核对](runs/r29/first/benchmark.log) |
| R30 | — | 无全档主测 |
| [R31](observability/iterations/r31-fullunion-pointer-ownership-repaired-not-promoted.json) | 3.94278 | [日志核对](runs/r31debug/evidence/child_benchmark.log) |
| [R32](observability/iterations/r32-down-tree-native-regression-not-promoted.json) | 1.46688 | [日志核对](runs/r32/evidence/r32childnative/benchmark.log) |
| [R33](observability/iterations/r33-stable-exponential-coefficient-negative-not-promoted.json) | 1.80579 | [日志核对](runs/r33/evidence/r33child1/benchmark.log) |
| [R34](observability/iterations/r34-den-first-original-canonical-pass.json) | 1.38252 | [日志核对](runs/r34/evidence/r34child2/benchmark.log) |
| [R35](observability/iterations/r35-q4lane8-native-regression-not-promoted.json) | 1.58716 | [日志核对](runs/r35/evidence/r35childfirst/benchmark.log) |
| R36 | — | 无全档主测 |
| [R37](observability/iterations/r37-bfloat2-native-original-canonical-pass.json) | 1.36299 | [日志核对](runs/r37/evidence/r37child/benchmark.log) |
| [R38](observability/iterations/r38-supplement-e9f7503f.json) | 1.36530 | [日志核对](runs/r38/evidence/r38child/benchmark.log) |
| [R39](observability/iterations/r39-supplement-22308da2.json) | 1.79680 | [日志核对](runs/r39/evidence/r39child/benchmark.log) |
| R40 | — | 无全档主测 |
| R41 | — | 无全档主测 |
| [R42](observability/iterations/r42-supplement-b0d789e5.json) | 1.27821 | [日志核对](runs/r42/evidence/r42child/benchmark.log) |
| [R43](observability/iterations/r43-mma-keybatch-native-canonical-pass.json) | 1.31543 | [日志核对](runs/r43/evidence/r43child/benchmark.log) |
| [R44](observability/iterations/r44-d64-mma-native-canonical-pass.json) | 1.30107 | [日志核对](runs/r44/evidence/r44child/benchmark.log) |
| [R45](observability/iterations/r45-balanced-queryfill-fullcanon.json) | 1.29620 | [日志核对](runs/r45/evidence/r45child/benchmark.log) |
| [R46](observability/iterations/r46-packed-private-q-native-near-tie-not-promoted.json) | 1.29912 | [日志核对](runs/r46/evidence/r46child/benchmark.log) |
| R47 | — | 无全档主测 |
| [R48](observability/iterations/r48-blocked-exp-native-regression-not-promoted.json) | 1.26501 | [日志核对](runs/r48/evidence/r48child/benchmark.log) |
| [R49](observability/iterations/r49-shared-exp-full-shape-canonical.json) | 1.29734 | [日志核对](runs/r49/evidence/r49child/benchmark.log) |
| [R50](observability/iterations/r50-common-selected-full-six-original-canonical-pass.json) | 1.27642 | [日志核对](runs/r50/evidence/child/benchmark.log) |
| R51 | — | 无全档主测 |

## 计时输出覆盖范围
从备份项目的日志和文本中提取以 shape 编号和 variant=solution 标识的逐档输出，以档位和数值序列去重。共 103 种序列，103 种有相同的证据序列，0 种是已收录输出的前缀。序列含中间快照、父版和复测，不能按序列数统计独立实验。
保留候选的 results.json 所列 SHA-256 均匹配。详细限制见项目 README 和逐轮记录。

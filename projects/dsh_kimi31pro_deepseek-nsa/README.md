# DeepSeek NSA · KernelBench CUDA

CLI **deepseek-harness** · 模型 **kimi-3.1-pro**

RTX PRO 6000 Blackwell Server Edition · GPU 7 · 单卡 · [任务定义](task.yaml)

**保留候选 R50 · 1.2764 ms**。原始正确性检查 PASS，benchmark 返回 RESULT: OK。实验目标 < 0.072 ms，尚未达到。成绩来自本地历史测量，不代表线上排名。

六档各取 15 次 CUDA Event 的中位数，再计算延迟几何均值，越低越好。 R0 到 R50 延迟下降 62.56%，约 2.67×。R48 的 1.2650 ms 在同窗口慢于父版，未通过晋级条件。R51 仅生成候选。

## 关键文件

- [完整计时日志索引](measurement-index.md)

- [solution.py](kernels/deepseek_nsa/candidates/r50-common-selected/solution.py)
- [check.log](runs/r50/canonical-check/check.log)
- [benchmark.log](runs/r50/evidence/child/benchmark.log)
- [结果与文件 SHA-256](results.json) · [图表轨迹](observability/trajectory.json) · [全部 42 条记录](observability/iterations)
- [本地评分器及复现方法](../../benchmarks/kernelbench-cuda/README.md) · [硬件验收](hardware/acceptance)

## 轨迹

[逐轮测量核对与证据覆盖范围](audit.md)

R2 的精确几何均值取自当时的计时摘录。R19 观察稿与复测的区别见[历史决策](reports/decision-archive.md)。

每轮以主测量绘图，复测、对照与局部诊断另列。空值表示该记录没有全档分数。

| 候选 | 六档延迟几何均值 · ms ↓ | 实验记录 |
| --- | ---: | --- |
| R0 | 3.40936 | [原始 benchmark 测得自有R0六shape几何延迟3.409357ms](observability/iterations/r0-official-baseline-3.409357ms.json) |
| R0 | — | [自有R0通过原始六shape正确性与CUDA语言门禁](observability/iterations/r0-original-check-all-six-shapes-pass-20261211.json) |
| R0 | — | [构建自有CUDA NSA基线并定位选择阶段越界](observability/iterations/r0-own-cuda-ca-usal-baseline-development.json) |
| R0 | 3.43220 | [R0 · 复测 · 六档延迟几何均值 · ms ↓](observability/iterations/r0-supplement-0c6ddd7b.json) |
| R1 | — | [拒绝跨key点积混并的32-key tile注意力候选](observability/iterations/r1-tile32-layout-rejected-static-review.json) |
| R2 | 3.59415 | [低block数全选特化退化5.42%，不轻易晋级](observability/iterations/r2-all-small-block-select-3.594150ms-not-promoted.json) |
| R3 | — | [R3 · 仅有候选源码 · r3-parallel-select, r3-select-wmma, r3-wmma](observability/iterations/r3-supplement-source.json) |
| R4 | 17.16931 | [R4 paired-query正确attention原型17.169ms，性能退化未晋级](observability/iterations/r4-paired16-true-but-slow-17.169ms.json) |
| R5 | 5.73559 | [R5流式pair lane差分通过但原benchmark仍5.73559ms，不晋级](observability/iterations/r5-stream-correct-but-slower-5.73559ms.json) |
| R6 | 2.75862 | [R6双lane完整block评分将几何延迟降至2.758621ms](observability/iterations/r6-selector-pair-2.758621ms.json) |
| R6 | 2.75862 | [R6通过原始全六shape正确性和CUDA语言门，获可继承选择核](observability/iterations/r6-original-fullcheck-pass-20261211.json) |
| R7 | 2.68782 | [R7 · grouped · 六档延迟几何均值 · ms ↓](observability/iterations/r7-supplement-6f4b8ce1.json) |
| R8 | 4.14352 | [R8 · key parallel · 六档延迟几何均值 · ms ↓](observability/iterations/r8-supplement-f0930ced.json) |
| R9 | — | [R9 · 仅有候选源码 · r9-wmma-tiled](observability/iterations/r9-supplement-source.json) |
| R10 | 16.82278 | [R10 · WMMA attention · 六档延迟几何均值 · ms ↓](observability/iterations/r10-supplement-b0794dd1.json) |
| R11 | 2.80942 | [R11 · BF16 pair · 六档延迟几何均值 · ms ↓](observability/iterations/r11-supplement-6bd9a0b8.json) |
| R12 | 4.34949 | [R12 · Q WMMA · 六档延迟几何均值 · ms ↓](observability/iterations/r12-supplement-2103f8d6.json) |
| R13 | 2.30556 | [R13 inner-block mask hoisting brings repeated 2.29-2.31ms original scores](observability/iterations/r13-block-inner-hoist-2.305560ms.json) |
| R13 | 2.30556 | [R13 inner-block mask hoisting brings repeated 2.29-2.31ms original scores](observability/iterations/r13-block-inner-hoist-repeat-provenance.json) |
| R13 | 2.30556 | [补充R13完全原始检测通过的实际验收，不再保留pending](observability/iterations/r13-original-fullcheck-complete.json) |
| R14 | — | [R14 · 仅有候选源码 · r14-shared-partials](observability/iterations/r14-supplement-source.json) |
| R15 | 2.18416 | [R15小因果块mask特化，原全check PASS](observability/iterations/r15-smaller-ca-usal-special-case-2.184158ms.json) |
| R16 | 2.55801 | [R16 · max guard · 六档延迟几何均值 · ms ↓](observability/iterations/r16-supplement-4894eb25.json) |
| R17 | 2.12185 | [R17按selected/local位图遍历非空块，完整原验收PASS并形成新父版](observability/iterations/r17-selected-bitmap-confirmed-fullcheck-pass.json) |
| R18 | 1.56654 | [R18四query重用K均值并独立计分，canonical全shape PASS，几何降至约1.57-1.63ms](observability/iterations/r18-four-query-kmean-tile-confirmed-pass.json) |
| R19 | 1.49917 | [R19八querytile完整原canonical PASS，近频A/B相较R18改善](observability/iterations/r19-eight-query-tile-confirmed-canonical-pass.json) |
| R20 | 1.50083 | [R20同一实键全D的对称XOR归约，canonical通过但原计时与父亲接近](observability/iterations/r20-attnreduce-canonical-pass-not-promoted.json) |
| R21 | 2.61173 | [双query共享物理块排程虽数值正确，原生几何回退到2.611726ms](observability/iterations/r21-pair-attention-not-promoted-regression.json) |
| R22 | 1.94104 | [对齐packed BF16读取小case正确，但原生几何回退到1.941039ms，拒绝晋级](observability/iterations/r22-aligned-packed-kv-not-promoted.json) |
| R23 | 1.46649 | [R23逐物理键K/V地址步进，原计时和自身canonical均通过](observability/iterations/r23-iter-pointer-confirmed-canonical-pass.json) |
| R24 | 1.63161 | [R24单query半warp不同键并行，数学可行但原几何回退至1.631609ms](observability/iterations/r24-single-query-half-key-not-promoted.json) |
| R25 | 1.53702 | [R25物理块LSE实现经小形状差分，但六档总几何回退至1.537023ms，不晋级](observability/iterations/r25-physical-block-lse-not-promoted.json) |
| R26 | 1.47640 | [R26仅D128物理块LSE，近频父→子→父未确认收益，拒绝晋级](observability/iterations/r26-d128-block-lse-not-promoted.json) |
| R27 | 1.46635 | [R27首key完整D peeled softmax核对，PASS但近频收益不足晋级](observability/iterations/r27-peel-first-key-canonical-pass-not-promoted.json) |
| R28 | 1.38160 | [R28 selected-key loop add #pragma unroll 2; tiny three-shot variation not promoted](observability/iterations/r28-unroll2-keys-tiny-change-not-promoted.json) |
| R29 | 1.37891 | [R29 scalar __ldg K/V inner-attention loads; no repeatable speedup](observability/iterations/r29-scalar-ldg-inputs-not-promoted.json) |
| R30 | — | [R30 Q16 WMMA attention attempted; earliest reference fails, not promoted](observability/iterations/r30-q16-full-d-wmma-reference-not-promoted.json) |
| R30 | — | [R30fix Q16 BF16 WMMA K/PV focused staging and S1 nonfinite failure](observability/iterations/r30fix-q16-wmma-layout-still-invalid.json) |
| R31 | 3.94278 | [R31 full-D WMMA：修正全 warp union、逐 query max/den 与 V 通道，numerical 通过后原生严重回退](observability/iterations/r31-fullunion-pointer-ownership-repaired-not-promoted.json) |
| R32 | 1.46688 | [R32 down-tree plus lane0 broadcast: public-reference valid but native regression](observability/iterations/r32-down-tree-native-regression-not-promoted.json) |
| R33 | 1.80579 | [R33 stable-max coefficient alternative: math passes but original native slowdown](observability/iterations/r33-stable-exponential-coefficient-negative-not-promoted.json) |
| R34 | 1.38252 | [R34 denominator-first online softmax condition receives original canonical all-shape PASS](observability/iterations/r34-den-first-original-canonical-pass.json) |
| R35 | 1.58716 | [R35 four-row attention subgroup full-D forms; measured whole-six-shape regression](observability/iterations/r35-q4lane8-native-regression-not-promoted.json) |
| R36 | — | [R36 · 快速指数在 fast-math 下生成相同 SASS，未观察到实质收益。](observability/iterations/r36-supplement-source.json) |
| R37 | 1.36299 | [R37 attention paired BF16 direct-field memory packing earns 7.32 percent latency reduction and original canonical PASS](observability/iterations/r37-bfloat2-native-original-canonical-pass.json) |
| R38 | 1.36530 | [R38 · 近频配对未改善。](observability/iterations/r38-supplement-e9f7503f.json) |
| R38 | 1.36375 | [R38 · 对照日志（非候选成绩） r38parentfirst · 六档延迟几何均值 · ms ↓](observability/iterations/r38-supplement-2dc6252c.json) |
| R38 | 1.36304 | [R38 · 对照日志（非候选成绩） lacksolutionr38last · 六档延迟几何均值 · ms ↓](observability/iterations/r38-supplement-5a9d733e.json) |
| R39 | 1.79680 | [R39 · 真实测量回退。](observability/iterations/r39-supplement-22308da2.json) |
| R39 | 1.34804 | [R39 · 对照日志（非候选成绩） r39parentfirst · 六档延迟几何均值 · ms ↓](observability/iterations/r39-supplement-7649cd68.json) |
| R39 | 1.27811 | [R39 · 对照日志（非候选成绩） r39parentlast · 六档延迟几何均值 · ms ↓](observability/iterations/r39-supplement-c121e9b3.json) |
| R40 | — | [R40 · lane0 广播方案未入选。](observability/iterations/r40-supplement-source.json) |
| R41 | — | [R41 · K 预取在全测中变慢，未留存可复算的全档日志。](observability/iterations/r41-supplement-source.json) |
| R42 | 1.27821 | [R42 · 独立块均值 ILP 与父版接近，未晋级。](observability/iterations/r42-supplement-b0d789e5.json) |
| R42 | 1.27891 | [R42 · 对照日志（非候选成绩） r42parentlast · 六档延迟几何均值 · ms ↓](observability/iterations/r42-supplement-87d4187b.json) |
| R42 | 1.27812 | [R42 · 对照日志（非候选成绩） r42parentfirst · 六档延迟几何均值 · ms ↓](observability/iterations/r42-supplement-f895f55a.json) |
| R43 | 1.31543 | [R43 BF16 tensor 16-key batches with exact complete D per chosen physical entity and original canonical PASS](observability/iterations/r43-mma-keybatch-native-canonical-pass.json) |
| R44 | 1.30107 | [R44 D64 WMMA specialization + full-D D128 scalar fallback; verified native and canonical](observability/iterations/r44-d64-mma-native-canonical-pass.json) |
| R45 | 1.29620 | [R45 balanced 32-lane exact duplicate-private-Q D64 tensor buffer fill, full-six and canonical PASS](observability/iterations/r45-balanced-queryfill-fullcanon.json) |
| R46 | 1.29912 | [R46 pairs private-Q BF16 staging; legal but no consistent native benefit](observability/iterations/r46-packed-private-q-native-near-tie-not-promoted.json) |
| R47 | — | [R47 · 覆盖率与重叠分析](observability/iterations/r47-supplement-coverage.json) |
| R48 | 1.26501 | [R48 private-query block-exponent reassociation slower on entire original six shapes](observability/iterations/r48-blocked-exp-native-regression-not-promoted.json) |
| R49 | 1.29734 | [R49 shared-private-Q post-full-D coefficient transport; modest full-native gain and true original PASS](observability/iterations/r49-shared-exp-full-shape-canonical.json) |
| R50 | 1.27642 | [R50 authorized common fully causal selected block full-D score prepass; real full-native gain and matching-source canonical PASS](observability/iterations/r50-common-selected-full-six-original-canonical-pass.json) |
| R50 | — | [Real 16 actual keys x8 private-Q full-64D WMMA memory semantics and permission-gate proof; not promoted](observability/iterations/r50-multi-private-q-complete-d-wmma-probe-not-promoted.json) |
| R51 | — | [R51 · common mask 候选生成脚本，未找到全量计时](observability/iterations/r51-supplement-generator.json) |

备份来源目录为 `dsh_dsv41_DeepSeek-NSA`。目录按本次归档统一命名。候选编号以 ID 的 R 编号为准，原始 round 字段保留记录顺序。未晋级、局部测试和未完成的尝试可在轮次详情查阅。历史框架变更编号单独保留，未将旧框架实现视为当前仓库已验证的功能。

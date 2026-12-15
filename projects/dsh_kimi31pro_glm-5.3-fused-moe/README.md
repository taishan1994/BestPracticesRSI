# GLM-5.3 Fused MoE · KernelBench CUDA

CLI **deepseek-harness** · 模型 **kimi-3.1-pro**

RTX PRO 6000 Blackwell Server Edition · GPU 6 · 单卡 · [任务定义](task.yaml)

**保留候选 R23 · 8.53%**。原始正确性检查 PASS，benchmark 返回 RESULT: OK。实验目标 > 11.30%，尚未达到。成绩来自本地历史测量，不代表线上排名。

[R0 初始实现](reports/r0-screening.md)已停止筛选，无全档成绩。首个六档测量为 R6（6.86%），当时完整正确性检查尚未确认。

六档各取中位时延，按原评分器计算 Roofline 达成率几何均值，越高越好。单档延迟仅供诊断。 R6 到 R23 提升 1.67 个百分点。R27 全量通过但仅 8.47%，R29 超出共享内存上限，R30 缺少完整原检结论。

## 优化前的 PyTorch 参考实现

2026-12-15 在 GPU 6 补测原题 [reference.py](../../benchmarks/kernelbench-cuda/problems-rtxpro6000/01_glm52_fused_moe/reference.py)。逐专家掩码筛选、FP32 矩阵乘法与累加，输出 BF16。输入种子 2026，10 次预热、15 次计时，每次清理 L2，取 CUDA Event 中位数。权重直接在 GPU 初始化，初始化不计时。六档按原题 FLOPs 和 500 TFLOP/s 峰值折算为 **1.176%**。该数值用于对照，不计入参赛成绩。

六档延迟几何均值 **49.547004 → 6.833965 ms**，R23 相对原始实现约 **7.250×**。保留版本沿用历史计时，未同场配对复测。[补测脚本](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/measure_reference.py) · [补测日志](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/gpu6.log)

| T | PyTorch (ms) | R23 (ms) | 加速比 |
|---:|---:|---:|---:|
| 4096 | 76.921249 | 12.654208 | 6.079× |
| 4127 | 73.917473 | 12.631744 | 5.852× |
| 1 | 7.773184 | 0.381984 | 20.350× |
| 8192 | 88.635361 | 18.148512 | 4.884× |
| 512 | 60.796799 | 9.210400 | 6.601× |
| 1000 | 62.118977 | 9.980992 | 6.224× |

## Agent 首版与首次计时

**R0** · 逐路由收集完整专家权重，使用 M=1 批量矩阵乘法，CUDA 完成激活和归并。初版筛选后淘汰，无六档成绩。R6 首次完成六档计时，正确性待确认。R7 首次完整通过检查，得分 7.87%。

[solution.py](candidates/r0/solution.py)

首个完整六档测点为 R6（6.86%）。按六档延迟几何均值计算，从 R6 到 R23 为 1.243×。R6 仅作计时对照。

## 关键文件

- [完整计时日志索引](measurement-index.md)

- [solution.py](candidates/r23/solution.py)
- [r23_cutlass_grouped.cu](candidates/r23/r23_cutlass_grouped.cu)
- [check-pass.log](runs/r23/check-pass.log)
- [benchmark.log](runs/r23/benchmark.log)
- [结果与文件 SHA-256](results.json) · [图表轨迹](observability/trajectory.json) · [全部 29 条记录](observability/iterations)
- [本地评分器及复现方法](../../benchmarks/kernelbench-cuda/README.md) · [硬件验收](hardware/acceptance)

## 轨迹

[逐轮测量核对与证据覆盖范围](audit.md)

R10 局部配对记录中的源码哈希与候选目录不一致。局部倍数不纳入六档总分。

每轮以主测量绘图，复测、对照与局部诊断另列。空值表示该记录没有全档分数。

| 候选 | 六档 Roofline 几何均值 · % ↑ | 实验记录 |
| --- | ---: | --- |
| R0 | — | [R0 初始实现 · 已停止筛选，未取得全档成绩](observability/iterations/r0-compact-routed-baseline.json) |
| R1 | — | [拒绝伪固定 M 的专家分组，改为显式 block→expert 映射](observability/iterations/r1-grouped-bucket-rejected.json) |
| R2 | — | [R2 · 统一 block 到专家的映射，完整正确性未确认](observability/iterations/r2-supplement-audit.json) |
| R3 | — | [FP32 全 expert 路径排除精度误解，并定位 pack 空块调查](observability/iterations/r3-fp32-expert-route-layout-investigation.json) |
| R4 | — | [以显式 source_flat 统一 packing 和加权 scatter](observability/iterations/r4-explicit-index-multishape-correct.json) |
| R5 | — | [R5 · CUDA 加权写回，开发差分通过，完成五档局部配对](observability/iterations/r5-supplement-source.json) |
| R6 | 6.86000 | [原生六形状最大分组基线 geomean 6.86%](observability/iterations/r6-full-native-baseline-0686.json) |
| R6 | — | [最大 active-expert M 分组取代逐 tile 权重复制](observability/iterations/r6-maximal-grouped-partial-pairs.json) |
| R6 | — | [原生 benchmark 首 shape 取得 29.27% roofline](observability/iterations/r6-native-shape0-roofline.json) |
| R7 | 7.87000 | [原 scored R7 全局 7.87%，small-GEMV 保持大形状优势](observability/iterations/r7-full-native-baseline-0787.json) |
| R7 | — | [R7 原版六形状×三seed×数值压力检查 PASS](observability/iterations/r7-full-correctness-pass.json) |
| R7 | — | [分段 profiler 确认各 stage 的热点在 grouped GEMM](observability/iterations/r7-large-profile-grouped-gemm-priority.json) |
| R7 | — | [小形状 GEMV 的两个 CUDA kernel](observability/iterations/r7-small-gemv-clocked-pair.json) |
| R8 | — | [R8 · 局部配对 vs R7](observability/iterations/r8-supplement-paired-r7.json) |
| R9 | — | [R9 · 局部配对 vs R7](observability/iterations/r9-supplement-paired-r7.json) |
| R10 | — | [真实 CUTLASS per-expert M 分组已正确但T512/1000未升分](observability/iterations/r10-r11-compact-gemm-correct-no-global-gain.json) |
| R10 | — | [R10 · 局部配对 vs R7](observability/iterations/r10-supplement-paired-r7.json) |
| R11 | — | [R11 · 局部配对 vs R7](observability/iterations/r11-supplement-paired-r7.json) |
| R12 | 8.46000 | [R12 完整原生六形状 geomean 8.46%，超过R7](observability/iterations/r12-full-native-warp-down-0846.json) |
| R12 | — | [按warp并行处理专家，减少小形状的重复归约](observability/iterations/glm52-r12-warp-role-reduction.json) |
| R12 | — | [R12 完整原版 完整六shape原检查 PASS](observability/iterations/r12-warp-down-original-check-pass.json) |
| R13 | — | [R13 · 局部配对 vs R12](observability/iterations/r13-supplement-paired-r12.json) |
| R14a | — | [扩展逐专家实际 M 的高 T 分支未晋级；不把数值正确作为升分依据](observability/iterations/r14a-exact-m-large-t-not-promoted.json) |
| R15 | — | [R15 M8桶：中T有一致小幅收益；高T必须保留待决而不是称全局提升](observability/iterations/r15-m8-mid-gain-large-incomplete.json) |
| R16 | — | [R16 · 原型停止与审计](observability/iterations/r16-supplement-audit.json) |
| R17 | 8.44000 | [R17 中T M8候选完整原检PASS；原生8.44%未晋级且定位主BMM热点](observability/iterations/r17-m8-native-0844-hot-bmm.json) |
| R18 | — | [R18两组M探针：局部offsets重构数值错误；保留全局source后正确但forward大幅变慢](observability/iterations/r18-grouped-m-probe-failed.json) |
| R18b | — | [R18B routed大权重复用raw transpose view：T512/1000同频无收益，不晋升](observability/iterations/r18b-raw-weight-view-neutral.json) |
| R19 | — | [R19 · 局部配对 vs R12](observability/iterations/r19-supplement-paired-r12.json) |
| R20 | 8.50000 | [R20 限定低T的有效CUTLASS路径，经全套原检PASS取得原生全局8.50%](observability/iterations/r20-selective-cutlass-r12-fallback-0850.json) |
| R21 | — | [R21 · 局部配对 vs R20](observability/iterations/r21-supplement-paired-r20.json) |
| R22 | 8.52000 | [R22 连续打包同一套GEMM参数：原检PASS并达到原生全局8.52%](observability/iterations/r22-contiguous-device-metadata-0852.json) |
| R23 | 8.53000 | [R23 去除重复GPU counts总量求和：原检PASS且六形状原生8.53%](observability/iterations/r23-remove-redundant-count-sum-0853.json) |
| R24 | — | [R24 低token shared专家旁路stream：数值有效但同频更慢，不晋升](observability/iterations/r24-shared-stream-not-promoted.json) |
| R25 | — | [R25 仅将threadblock M32→16：四shape正确但T512明显回退，不晋升](observability/iterations/r25-tile-m16-not-promoted.json) |
| R26 | — | [R26 CUTLASS HostPrecompute调度：数值相同但T512同频回退，不晋升](observability/iterations/r26-host-precompute-not-promoted.json) |
| R27 | 8.47000 | [R27 CUTLASS N tile 128→256：完整原检PASS且原生8.47%，低于R23不晋级](observability/iterations/r27-cutlass-n256-native-0847.json) |
| R28 | — | [R28 exact-count上限512→1024：准备序列差分通过但T1000同频回退，不晋级](observability/iterations/r28-exact-t1024-not-promoted.json) |
| R29 | — | [R29 grouped K32→64且5 stages：184336B shared超过GPU启动上限，无有效成绩](observability/iterations/r29-k64-resource-limit.json) |
| R30 | — | [R30 · 局部配对 vs R23](observability/iterations/r30-supplement-paired-r23.json) |
| R30 | — | [R30 · 局部配对 vs R27](observability/iterations/r30-supplement-paired-r27.json) |

备份来源目录为 `dsh_dsv41_GLM-5.3-Fused-MoE`。目录按本次归档统一命名。候选编号以 ID 的 R 编号为准，原始 round 字段保留记录顺序。未晋级、局部测试和未完成的尝试可在轮次详情查阅。历史框架变更编号单独保留，未将旧框架实现视为当前仓库已验证的功能。

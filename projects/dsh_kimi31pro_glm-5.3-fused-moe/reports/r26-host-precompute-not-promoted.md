# R26：HostPrecompute Tile 调度——数学有效，性能不晋升

## 结论

**仅采用一次已实测的完整forward负向筛选，不晋升。** R26保留R23的 `TB32×128×32`、warp `16×64×32`、K32和5 stages，唯一算术结构变化是将CUTLASS的 `GroupScheduleMode::kDeviceOnly` 改为 `kHostPrecompute`，使用对应的 `ProblemInfo(problem_idx, problem_start)` 运行时调度元数据。

此前完整原版 `check.py PASS`、原生全六形状 **8.53%** 的**R23**仍是**当前有效最佳**。R26并未运行全套原版验证，也没有自己的原生全局分数，不能借用R23的成绩或当成已经超过11.30%的证据。

## 实现范围

新变体仍在每个当前forward上重新构建active experts、counts、row_offsets、真实原始BF16的GPU指针和ld；保留两次Grouped GEMM、SwiGLU、共享专家路由散射(weighted FP32 scatter)及 **CPU总行数与packed.size(0)相等**的强检查。`args.host_problem_sizes`是`coords.data()`，为原库 **当前**每expert(M/N/K) coords；预排空间只包含问题编号/该问题起始tile，它**不**是预存的输出张量或“旧答案”。

CUTLASS父类会在 `kRequiresPrecomputation==true` 时使用CPU host_workspace生成预调度信息，再复制到GPU workspace。调用前根据`G::get_workspace_size(args)`分配设备空间并让workspace拓domain延长至run结束。**host到设备工作区复制和初始化开销是原完整forward路径的一部分，并没有把它移到计时之外**。

## 正确性筛查

`runs/r26/diff.log` 使用原state、原 `reference.get_inputs`、相同seed42、T=1/129/512/1000，**bad=0**。

- T=1 最大绝对差0.015625；
- 其余三形状最大绝对差0.03125。

这说明**列表映射和原始专家数据语义没有因换成host调度发生变化**，但这些**开发数验不是原始全检或分数**。

## 实测匹配时延

由GPU6 UUID固定的 `paired_clock_bench.py`在同一原始参数state、`T=512`、三组交替A/B上以原`time_fn`进行完整forward。每边首末SM/MEM相同才纳入，保留拒绝项。

| 顺序 | R23 A (ms) | R26 precomputed B (ms) | A/B | SM/MEM (MHz) |
| ---: | ---: | ---: | ---: |
| 1 | 9.245184 | 9.324992 | 0.99144 | 2272/12481 |
| 2 | 9.251808 | 9.314784 | 0.99324 | 2272/12481 |
| 3 | 9.245888 | 9.309504 | 0.99317 | 2272/12481 |

R26约慢 **0.64%–0.86%**。另有1个因端时钟不符合严格一致的拒绝采样，原样保存在`paired.json`中，不用剔除它对结论挑选。该证据只意味该特定**当前** API/host预调度实现没偿还建表和传输成本，并不意味着**任意其它kernel分块方式已被排除**。

## 源身份

- wrapper SHA256 `f64b1fc5b3c5708eb8cd08c9d3b0a6dc802c7b1002f10b1aa35c7b9ae77d36b1`
- 实际CUDA sidecar SHA256 `f64a3ed9d5df88852b0fcd34a673798182a19ffcb8a2982171bb6168fba1a75b`
- baseline wrapper SHA256 `ceab2f523103e5c536fd910edfa5911456ee158fa83b6ba9a2437ba5bc2aadd5`（R23）

## 方法学保留和下步边界

- **不要重复复制**刚测过的调度替换、宣称名字是“预调度”就局内更快。须从**真正主Grouped GEMM**的数据访问、每expert真实small-M分布及其K/N并行/共享tile布局重新找候选。
- 原始完整流程**仍是原参考差分→按冻结`time_fn`全forward三次同首末SM/MEM配对→独立全套原检PASS→同一包的原六形状原始score**。开发差分正确或只是能编译都不能替代正式高分。
- 不访问其他GPU、不声明锁频、不修改check/timing或容差，也不借用其他模型的优化轨迹。

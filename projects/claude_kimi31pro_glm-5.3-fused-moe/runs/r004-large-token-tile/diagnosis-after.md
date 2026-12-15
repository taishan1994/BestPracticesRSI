# R004：large-token tile 结果

## 决定

不采用 C003，不建立当前计划的 adaptive-tile candidate；C002/C003 与生产 C001 源保持不变。本轮不是官方六档 benchmark，不增加官方轨迹分数，生产/官方最佳仍为 C001 `0.0908`。

## 实测配置与门禁

GPU6 UUID；C002 RowMajor 128×128×32 / warp 64×64×32 / 4 stages，对 C003 64×128×32 / 同 warp / 3 stages。共享 GPU diagnostic reference 验证 T=4096/4127/8192 两边 nominal，之后相等10 warmup、15 samples、3 rounds、AB/BA 交错、L2 flush、CUDA event。

所有 CSV 原始采样、双方 max_abs/max_excess、工具/源哈希和每轮括号见 `paired-c002-c003/compare.json`；核对和各轮状态简表见 `paired-c002-c003/summary.json`。

| T | nominal | 有效 round | C002/C003 speedup | 频率/event解释 |
| --- | --- | --- | --- | --- |
| 4096 | 双方通过，max_abs 0.03125 | 3/3 | 0.965436, 0.964695, 0.963472 | 三轮均 SM2422 / memory12481 / 0x0；一致退化 |
| 4127 | 双方通过，max_abs 0.03125 | 2/3 | 0.990633, 0.991183 | 两个有效轮为2422/12481/0x0；无关轮不使用；round0有2415到2422及0x0/0x4状态变化 |
| 8192 | 双方通过，max_abs 0.03125 | 0/3 | null，**没有可晋级speedup** | round0有SM2220/2407/2415和0x0/0x4变化；其余两轮也发生SM2407/2415变化。原始ms保留但不解释成收益 |

两侧 max_excess 相同且负，c003 使用未修改官方 tolerance 和 reference。这个 nominal 集合不替代完整54组合。

## 与前三个形状合并理解

- 旧 C002/C003 在 T=1的3个有效轮中方向不稳；T=512/1000各有3个有效轮，C003一致轻微退化。
- 新 T=4096的3个有效轮为约3.5%–3.7%退化；T=4127的2个有效轮约0.9%退化。
- 旧、新工具哈希分别保留；没有回填或用旧规则重标旧 pair。T=8192的0有效轮既不能算退化，也不能算改善。
- 因此**均匀64-token tile在大形状也没有测得可晋级的明显改善**。若未来重新提出特定 T=8192 假设，必须有新的同频配对结果，不能把当前0有效轮用作依据。

## 静态形状推导只用于提出假设

`route-tile-static-analysis.json` 使用本地官方 `reference.get_inputs()`、seed2026，在CPU-only下重建路由分布。它不是任何其他模型trace，也不是GPU occupancy/counter数据。只比较形状量，没有声称这些数量等于实际CTA或测得流量：

| T | 64 token tiles（含shared） | 128 token tiles（含shared） | 64的padding extent/实际token | 128的padding extent/实际token |
| --- | ---: | ---: | ---: | ---: |
| 512 | 264 | 260 | 3.6667 | 7.2222 |
| 1000 | 272 | 264 | 1.9342 | 3.7547 |
| 4096 | 699 | 408 | 1.2135 | 1.4167 |
| 4127 | 700 | 407 | 1.2061 | 1.4026 |
| 8192 | 1279 | 698 | 1.1102 | 1.2118 |

减少padding同时增加细粒度tile数量；权重访问、并发和调度竞争解释不能仅凭几何ratio决定。实测未证明预想的性能收益，因而不再把静态padding比率转写成“tensor utilization提高”。

## 下一步

C004已有直接C001局部配对和五种cache正确性证据，成为下一个完整验证对象。另开 R005 执行未修改的完整54组合、独立 audit、原始六档 benchmark；不再当前分支衍生 mixed tile。未完成硬件压力和稳态验收，没有锁频、绕过NVML或启用未授权的counter。

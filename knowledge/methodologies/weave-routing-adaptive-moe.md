# Weave：按真实路由调度 MoE Megakernel

MoE 专家并行（EP）中，各 GPU 的通信量和计算量可能同时变化，且变化方向不同。Weave 的启发是先分开计量这两类负载，再按 GPU 和执行阶段分配 warp，最后用最慢 rank 和端到端结果判断收益。

## 论文方法与结果范围

Weave 使用本轮路由计数联合选择每 GPU 的空间配置和阶段策略。空间配置调整通信与 epilogue warp 的配比。阶段策略在开头协助拉取输入，中段按负载选择直接发送输出或把 scatter 交给空闲通信 warp，尾部根据每个 token 的结果就绪情况执行归约。Weave 是被测调度方案，[WeaveProfiler](weaveprofiler-intra-kernel-profiling.md) 可用于观察类似的算子内部流水线。[论文 v1，§II–III](https://arxiv.org/html/2611.27765v1#S3)

| 论文口径 | 对照与结果 |
| --- | --- |
| MoE 层，8×SM103，EP8 | 相对 DeepGEMM-MegaMoE 几何平均 1.30× |
| MoE 层，8×SM90，EP8 | 相对 DeepGEMM-MegaMoE 几何平均 1.24× |
| MoE 层，16×CDNA3，EP16 | 相对最快官方 RCCL+AITER 路径几何平均 1.44× |
| 端到端延迟，8×SM90 | 相对 MegaMoE，Decode 1.08×（128 token，4K 上下文），Prefill 1.01×（16K token），均为几何平均 |

层级实验使用真实路由和合成权重、激活，报告最慢 GPU 的延迟中位数。端到端结果来自论文的固定测试点，本项目应另测服务吞吐、TTFT、TPOT 和 SLA。[论文 v1，§IV 与表 IV](https://arxiv.org/html/2611.27765v1#S4)

## 在 BestPracticesRSI 中如何验证

| 步骤 | 采集或验证什么 | 据此做什么 |
| --- | --- | --- |
| 1. 冻结真实路由 | 分开保存每 rank 去重后的跨卡 dispatch token、每专家的 token–expert 对、scatter 字节和 tile 填充行数 | 按实际通信量和 GEMM 工作量分桶。一个 token 选中同一目标卡多个专家时，通信输入与专家计算分别计数 |
| 2. 定位关键路径 | 观察发射后等待首批输入、搬运结束后资源空闲、epilogue 写回和结束归约等待 | 按关键路径分清是输入供给、计算、输出回传还是慢 rank 拖尾。记录最慢 rank 及其负载 |
| 3. 先做静态消融 | 用同一批路由回放比较原配置、只改通信/计算配比、只改 scatter 路径、配比与路径联合变化 | 独立计量 handoff、同步、寄存器、占用率及上游阻塞变化，再决定是否值得做运行时选择 |
| 4. 校准选择器 | 在目标机测链路饱和点、有效显存带宽、实际 tile 的计算和写回速度、handoff 开销 | 用少量候选构建近似模型，区分可重叠路径与串行路径。留出未参与校准的路由，与穷举最优及静态默认分别比较 |
| 5. 检查归约与回退 | 对空专家、严重倾斜、重复目的卡、padding、延迟 rank 和跨轮缓冲复用做检查 | 验证输出就绪、归约语义和异常恢复。保留已测的静态后备配置，统计选择器额外耗时和尾部退化 |
| 6. 回到服务验证 | 保持模型、硬件、拓扑、并行度、量化与缓存一致，分别测 Prefill 和 Decode | 先做无探针配对复测，再用项目基准确认服务收益，最后重新定位瓶颈 |

## 适用边界

- **EPLB 和 warp 调度分别验证。** EPLB 改变专家放置，warp 调度处理卡内资源分配。路由更均衡也可能让单专家 token 更少，增加 tile 填充或权重读取。建议交叉比较四组配置：原方案、仅 EPLB、仅调度、两者叠加。论文 §IV-F 给出了不叠加收益的实例。
- **GPU 架构和链路要重新校准。** 论文中的最佳切换点、寄存器分配和链路参数属于原实验。NVLink、PCIe 与跨节点链路分开建模。单卡 Qwen4 可借用真实路由回放和 tile 填充分析；跨卡 pull/scatter 调度要在实际开启 EP 的部署中验证。
- **在 Kimi PD 项目区分两条通信路径。** 同一阶段内的 EP dispatch/scatter 与跨 Prefill/Decode 的 KV 交接各自测量。先用真实轨迹确认 MoE 是否占关键路径，再按 [测试基准](../../benchmarks/README.md) 中的 B4 做服务确认。

用 [profiling 证据模板](../../OptimizationRSI/templates/profile-evidence.md) 记录采集范围与扰动，用 [算子优化契约](../../OptimizationRSI/templates/operator-optimization.md) 锁定形状、参考输出和晋升条件。轮次记录应附路由样本出处、测量口径与前后时间线，避免用单张卡或单个算子的峰值代替联合收益。

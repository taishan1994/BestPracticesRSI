# 从 SGLang 与蚂蚁 H20 部署实践提炼 MoE 优化方法论

用于 DeepSeek 类 MoE 模型的阶段部署、专家负载均衡、通信计算重叠和 SLA 分档调优。硬件验收通过后，结合 [昇腾部署方法论](ascend-deepseek-deployment.md) 的成本分析和 [异构 PD 方法论](metax-heterogeneous-pd-serving.md) 的 KV 交接检查，选择适用实验。

## 来源与证据范围

来源为 Tianyu Zhang、Peng Zhang、Yusong Gao、Yun Zhang 于 2025-09-26 发布的 *Together with SGLang: Best Practices for Serving DeepSeek-R1 on H20-96G*。文章讨论蚂蚁与 SGLang 的部署及优化实践，性能章节标注 SGLang v0.5.2。访问日期为 2026-12-03，下载 HTML 的 SHA256 为 `4748c58f50358cdde78709681ee733cd36599a76683142c366d6b7cfee3f1ba0`。网页内容可能更新，复现时同时归档使用的正文、图表及代码 revision。 [原文](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/)

本文按原文章节提炼方法，并补充本项目的记录字段、对照实验和发布检查。原文在 H20/Hopper 上的具体数值作为外部证据保存。迁移到其他设备、框架版本或模型时重新确认适用性。

## 1. 按硬件瓶颈、扩缩容和故障范围选择部署

原文 Challenges 与 Deployment Strategy 从 H20 的算力、内存及互联特征出发，为 Prefill 选择单节点 TP8，为 Decode 选择双节点 Attention-DP16 与 MoE-EP16。Prefill 的选择同时考虑 TTFT 和扩缩容，Decode 的选择还考虑通信域与故障影响范围。 [原文章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#deployment-strategy)

新项目先记录验收所得的设备内存、有效算力、节点内外带宽和资源限制，再填写以下候选表。

| 阶段 | 必须回答的问题 | 本项目的验证动作 |
| --- | --- | --- |
| Prefill | TP 能否满足单实例时延和容量，跨节点方案节省了什么、增加了什么 | 固定总资源，比较输入长度、并发、排队、TTFT 及扩缩容后的缓存行为 |
| Decode | EP 扩大后专家权重搬运减少多少，跨节点流量增加多少 | 逐个 batch 档扫描 EP、TP/DP 配置，测每卡吞吐、TPOT、总资源和跨节点字节数 |
| 服务整体 | P 侧是否因排队成为瓶颈，故障会影响多少请求 | 按到达率扫描 P:D 比例，观察队列、KV 交接和故障后的容量恢复 |

原文 EP16/EP32 比较中，优势随 batch 档变化。复现时保留「batch/GPU、全实例并发、EP/DP/TP 含义」的映射。不同 EP 规模的实例总吞吐、卡均吞吐和 SLA 有效吞吐分别报告，资源档变化时新建比较组。

## 2. Prefill 先定位 Attention、MoE 和 TP 冗余

原文 Prefill 优化按三个观察推进，包括长序列 Attention 开销、超预期 MoE 时延，以及 TP 中重复的通信与前序计算。 [原文优化章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#optimizations)

1. 按输入长度、prefix 长度和 batch 建 Attention 形状集。原文使用 `se = extend × (extend + prefix)` 辅助选择 MHA/MLA 路径。本地分别测可用实现，再标定选择阈值并做数值回归。
2. 对 MoE 记录真实路由下的每专家 token 数，检查 scale 计算、down projection 数据访问和 GEMM 配置。微基准同时覆盖真实不均匀分布和规整形状。
3. 画出 TP 前后数据依赖，检查 AllReduce、RMSNorm、QKV projection 是否存在可消除的重复计算。原文通过 ReduceScatter、局部计算与 AllGather 重排路径，目标机须核验分片语义和前后输出。
4. 逐项加入候选，记录局部耗时、输入吞吐、TTFT、峰值显存与质量。多项组合后确认收益及相互影响。

## 3. 专家均衡同时考虑计算量和共激活关系

原文 Load Balance 提出的 Expert Affinity EPLB 在专家负载之外收集 top-k 共激活关系，以调整节点间专家放置。 [原文负载均衡章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#load-balance)

本项目建议按以下顺序验证。

1. 采集每层专家激活次数、token 数、每卡计算耗时和节点间流量。明确采样窗口、开销及实际路由分布。
2. 构造专家共激活矩阵，将经常共同服务同一批 token 的专家视为放置线索。同时约束显存、专家副本及每卡计算量。
3. 依次对照关闭 EPLB、普通 EPLB 和亲和性 EPLB。在相同样本、资源与负载下检查计算均衡、跨节点传输、吞吐和尾时延。
4. 用另一批输入和路由分布变化复测放置策略。若局部通信减少却导致某卡过载，按整体 SLA 淘汰该候选。

文章所链的亲和性 EPLB PR 给出不同负载下的结果，收益随指标和负载变化。采用时检查目标版本的实现、迁移代价及正确性，并锁定实际代码 commit。 [实现与实验线索](https://github.com/antgroup/sglang/pull/2)

## 4. 把动态负载调整移出推理关键路径

原文异步调整方案将放置决策与推理解耦，采用分层传输减少迁移干扰。迁移策略在稳态均衡与调整期间的开销之间取舍。 [原文负载均衡章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#load-balance)

本项目把「保持当前放置、同步调整、异步调整」作为三个对照。分别测稳态性能和路由变化后的收敛时间，记录迁移字节数、网络与 HBM 争抢、TTFT/TPOT 尾部波动。

实现检查补充专家映射版本、目标权重就绪、切换时刻、在途请求一致性和失败回退，避免读取尚未完成迁移的权重。异步队列过载时限制调整频率和迁移预算。均衡指标需写明公式、统计层级及采样窗口，使用可复算的定义。 [异步调整实现线索](https://github.com/sgl-project/sglang/pull/8529)

## 5. 用数据依赖和到达顺序决定如何重叠

原文指出，H20 小 batch 下 TBO 可能引入额外 GEMM 计算，达到收益所需的 batch 又受 TPOT 限制。其 SBO 在单 batch 内寻找独立计算与可预测数据流。 [原文 SBO 章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#sbo-single-batch-overlap)

| 路径 | 原文设计线索 | 本地验证重点 |
| --- | --- | --- |
| Dispatch 接收 | token 可能乱序到达，与有序 GEMM 波次难以对齐，优先重叠不依赖接收数据的共享专家计算 | 用时间线测等待、共享专家耗时及实际隐藏比例 |
| Down GEMM → Combine 发送 | GEMM 顺序产出，以每专家、每 `block_m` token 的完成信号驱动发送 | 验证可见性、signal 复用、边界块及发送顺序 |
| 无重叠 / TBO / SBO | 可执行方案的成本随 batch 与硬件改变 | 同 batch、同路由比较额外计算、带宽争抢、端到端吞吐和 TPOT |

信号协议还需覆盖错误退出和超时，检查死锁及部分输出。原文方法依赖 DeepEP/DeepGEMM 等协同修改，本地锁定全部依赖和接口。 [SBO 实现线索](https://github.com/sgl-project/sglang/pull/9660)

## 6. kernel 按实际形状和架构选择

原文 Decode Computation 讨论 Hopper 上的 FP8 MLA 与 swapAB。前者调整 TMA/WGMMA 流水、共享内存和数据布局，后者针对小或不规则 M 维改善 GEMM 分块。 [原文计算优化章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#computation)

本地先从真实 batch、序列长度和专家负载中导出形状，分别测 BF16/FP8 Attention 及原始/swapAB GEMM。检查量化误差、尾块、对齐、布局转换、缓存和流水开销，再做组合消融。

Hopper 的 WGMMA 约束、TMA 和原文 tiling 选择需按目标架构重新核对。模型精度、KV 精度和 Attention 内部精度分别记录，跨平台可执行路径在质量回归后才进入正式比较。

## 7. 用通信矩阵指导诊断与复测

原文 DeepXTrace 周期采集计算和通信指标，聚合 rank 间时延矩阵，再检测行、列和单点异常。 [原文可观测性章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#observability)

本项目在 `runs/` 保存带时间戳的计算耗时、路由分布、rank 对通信量与时延。热力图用于选择排查方向，z-score 等异常分数同时保留参考窗口和原始值。

发现某行或列异常时，交叉核对相关 rank 的计算、负载、设备及网络。单点异常用同消息大小的链路测试和对应端点复测确认。分布变化或同步等待也可能造成通信矩阵异常，根因结论需要定向对照。长期采集额外测量其 CPU、网络及推理开销。

## 8. 按 SLA 扫描 batch 与 MTP，补齐测量口径

原文 Tiered Online Inference Serving 使用不同 batch/GPU 与 MTP 参数满足分档服务。本项目沿用已冻结的 InferX 策略，再搜索可行配置。 [原文分档服务章节](https://www.lmsys.org/blog/2025-09-26-sglang-ant-group/#tiered-online-inference-serving)

每档建立 batch 上限、MTP steps/top-k/draft tokens、实际接受长度、TPOT、TTFT、有效吞吐和质量的曲线。用真实业务样本校准投机收益，在低并发和饱和区分别测量。选择通过全部门禁的最优点，并验证到达率变化、突发和 Prefill 排队。

原文参考配置与测量的复现边界如下。

| 章节 | 原文口径 | 本地处理 |
| --- | --- | --- |
| Prefill Environment | 单节点 8 卡，基线 BF16 + fa3，随机输入 4096、输出 1，512 prompts，吞吐归一到单卡 | 属于阶段性能测试，完整服务另测正式输出长度、TTFT 与排队 |
| Decode Environment | 双节点 16 卡，基线包含 MTP，随机输入 4096、输出 1536 | 记录基线投机配置及实际接受行为，分析每一新增优化的增量 |
| Decode Metrics | 同 batch 的 100 条 Decode batch 日志取吞吐中位数 | 用于解释运行时局部效率，同时报告客户端全窗口吞吐、达标率与尾时延 |
| Tiered Serving | 原文阈值使用严格小于，本项目已有阈值采用小于等于 | 比较时显式记录边界规则，按本任务冻结政策评估 |
| Reproducibility | 发布时多仓库优化分布在 PR，计划提供专用分支和镜像 | 复现前实际核查分支、镜像与 PR 内容，固定 commit、digest 和参数 |

原文 MTP 段落存在待核对文本。其接受长度列表随 draft 配置增加而上升，后文却描述较多 draft 带来更短接受长度。大 batch 示例中的前后配置也被写成相同值。将相关配置比较标为待确认，并回查图、代码或重新测量，明确「接受长度」与「接受率」的不同定义。

## 9. 接入 OptimizationRSI

在 `reports/optimization-plan.md` 增加适用的实验组。

1. P/D 部署和 EP 规模扫描，包含资源、故障范围与排队。
2. 关闭/普通/亲和性 EPLB，以及同步/异步迁移的对照。
3. 无重叠/TBO/SBO 和 Attention/GEMM kernel 消融。
4. batch × MTP 的分档 SLA 曲线及实际接受行为。
5. 通信矩阵异常的定向复测和低开销观测验证。

每轮从剖析选一个主要瓶颈，保留对照配方、路由样本、局部指标和端到端门禁。局部 kernel 或日志吞吐提升通过本项目的质量、SLA、稳定性和有效吞吐确认后，再晋升候选。结项时归档配方、依赖、测量口径、失败经验和恢复证据，按框架规则清理。

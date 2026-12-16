# InferenceForge 如何在用户解码速度约束下优化推理吞吐

在长短请求混跑时，先固定每位用户需要的解码速度，再比较每张卡能服务的总吞吐。InferenceForge 用实际请求分布找到慢路径，用小实验检验原因，最后把候选放回一小时 AgentX 负载，检查收益能否留在服务端。

**外部方法论 · 2026-12-16**　Jesse Cai、Huimin Zeng、Yuxuan Lu、Dakuo Wang、Kai-Wei Chang，[InferenceForge: Agents Optimizing Agentic Serving](https://agenteconomics.org/posts/inference-forge)。页面标注发布于 2026-11-09，公开参照取自 11 月 10 日的 [InferenceX](https://inferencex.semianalysis.com/)。本文依据团队技术文章和图注，数值均为作者报告。本仓库未复跑。作者链接的 SGLang 分支 PR 当前无法公开读取，具体代码、合并状态及完整 Agent 提示词均未验证。

## 1. 先定义什么叫更快

对同一模型、硬件和流量，每个并发配置产生一个点。令 **u** 为每位用户解码速度的中位数，单位 tok/s/user，**q** 为每卡总吞吐，单位 tok/s/GPU。给定门槛 **s**，取 **Q(s) = max { qᵢ | uᵢ ≥ s }**。若没有配置达标，就记录无合格点。把不同门槛下的最佳值连起来，得到服务前沿。

例如一组假设数据中，配置 A 每卡 15,000、用户中位速度 25，配置 B 每卡 12,000、用户中位速度 35。门槛设为 30 时，B 才能入选。中位数达标也不保证每位用户都达标，线上还要看低分位解码速度和首 token 等待时间。

**[图 1 · Kimi K3 的九轮搜索](https://agenteconomics.org/posts/inference-forge/figures/k3-iterations.png)**

在单节点 8×B300 上，作者用三天做了九轮迭代。每轮取用户速度至少 30 tok/s 时的一小时最佳结果。图中的第 0 点是外部公开参照。8.9k → 12.8k tok/s/GPU 对应作者报告的约 43% 提升。图中数值已舍入，用这两个数复算约 43.8%。要归因到某个补丁，还需保留同一分支未改动时的实测值。

## 2. 从真实负载构造能推翻假设的小实验

作者将编码 Agent 接入测量环境、执行工具和评估套件。它可以读取缓存命中率、内核耗时，自行编写测试并提交修改。下面三个案例说明应测什么，以及怎样防止把局部改善误写成整机收益。

### 解码时长请求拖慢整个批次

**[图 2 · 固定 40 个请求，改变长度分布](https://agenteconomics.org/posts/inference-forge/figures/fix1-split-kv.png)** · [作者引用的 PR 3](https://github.com/jcaip/sglang-fork/pull/3)

原来的切分策略只看请求数。并发达到 40 时，每个请求的上下文读取只分到一个线程块。均匀长度下为 55 μs，AgentX 分布下为 417 μs。作者尝试每个请求至少分成 8 份，在含一条 900K token 请求的测试里从 522 降到 126 μs，约 4.14×。

55 与 417 比较输入分布，522 与 126 比较同一构造负载下的两个实现。复现时配对记录总 token、最大长度、长度分位数、切分数量及归并开销。另测全短请求，确认额外归并何时开始抵消收益。

### 长 prefill 的状态更新只有少量 SM 工作

**[图 3 · 32K prefill 的分段递推](https://agenteconomics.org/posts/inference-forge/figures/fix2-parallel-scan.png)** · [作者引用的 PR 1](https://github.com/jcaip/sglang-fork/pull/1)

每次更新处理 64 个 token，32K 输入需要串行推进 512 次，原实现仅使用 148 个 SM 中的 48 个。作者把仿射递推分成八段并行处理，再衔接各段状态。单块耗时从 1,199 降至 426 μs，约 2.8×。

**迁移推导**。若每段能写成 Fᵢ(x) = Aᵢx + bᵢ，则先执行第 1 段再执行第 2 段，合成参数为 (A₂A₁, A₂b₁ + b₂)。组合有结合性，允许并行扫描，但不能随意交换顺序。实际测试需同时比较各段边界、最终状态和后续 decode 输出，覆盖尾段不足 64 个 token 的情况。

### 前缀缓存命中后仍有重复搬运

**[图 4 · 100K 缓存前缀的单层打包](https://agenteconomics.org/posts/inference-forge/figures/fix3-prefix-pack.png)** · [作者引用的 PR 2](https://github.com/jcaip/sglang-fork/pull/2)

原路径先跨步重建 K/V，再单独转换成 FP8。作者将打包和转换合并，单层从 889 降至 180 μs，约 4.94×，报告与原有转换结果逐位相同。这个结论只比较两种打包实现。复现时要检查缩放参数、页边界、非连续页、空前缀以及缓存未命中路径。

### 哪些收益能归到服务端

| 迭代 | 同轮改动 | 满足门槛的每卡吞吐 | 作者报告增幅 |
|---|---|---:|---:|
| 5 | 长上下文拆分和分段递推 | 10.9k → 11.8k | 7.5% |
| 6 | 前缀打包融合和 MoE 路由改动 | 11.8k → 12.3k | 4.4% |

同轮包含多项改动，无法单独确定每项贡献。若要分摊收益，在相同回放下跑父版、只改 A、只改 B、同时改 A+B 四组。每组都重新检查用户速度，额外记录固定并发下的差值，区分代码收益与重新选择并发的收益。

## 3. 三个模型的对照条件

| 原图与公开参照 | 作者配置 | 结果与解释 |
|---|---|---|
| [图 5 · Kimi K3](https://agenteconomics.org/posts/inference-forge/figures/kimi-k3.png) · [vLLM](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/31893747354/attempts/2) | 8×B300 | 不限用户速度时峰值 16.2k tok/s/GPU，较公开峰值高 29%。受限结果为 12.8k，分母不同。 |
| [图 6 · Kimi K3.1](https://agenteconomics.org/posts/inference-forge/figures/kimi-k3-1.png) · [SGLang](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41932307764/attempts/1) | 8×B300 | 每卡 23.7k、用户速度 56，对照每卡 22.6k、用户速度 53。吞吐约高 5%。 |
| [图 7 · GLM-5.3](https://agenteconomics.org/posts/inference-forge/figures/glm-5-3.png) · [Dynamo](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/38356572105/attempts/2) | 4×B300 | 公开对照为 GLM-5.2。相对该参照峰值每卡吞吐高 12%，p90 首 token 时间 13.2 → 4.5 秒。只支持跨版本比较。 |

后两组结果不能证明 K3 的三项改动分别在其他模型上生效。文中的 Kimi 和 GLM 是被服务的模型，不能据此填写优化 Agent 使用的模型名称。

## 4. 在本仓库建立一次可复核的回放

下面是本地实验设计。当前 RTX PRO 6000 上的 GLM-5.3 Fused MoE 六档 Roofline 用于选择待测内核。服务端收益还需要独立测量。

1. **冻结起点**。记录引擎提交、模型修订、量化、卡型与卡数、并行度、流量文件摘要和预热方式。把未修改引擎、外部公开参照、本轮父版分成三个字段。另记负责改代码的 CLI 和模型。
2. **重建异常**。从回放中抽取普通短请求、单条超长请求混入、高前缀复用三类窗口。分别记录排队、prefill、decode、缓存命中率、长请求占比与最耗时内核。按同一到达顺序做对照。
3. **小实验验证原因**。固定批次，单独改变长度偏斜、有效前缀长度或路由分布。明确哪项指标应下降。若只看到微基准改善，先检查这段代码在整条请求路径中的占比。
4. **服务验收**。先跑正确性、稳定性和短回放，再用同一组并发档位完成一小时验证。记录用户解码速度中位数及低分位、每卡吞吐、p90/p99 首 token 时间、错误率、显存峰值。门槛预先写入任务，未达标的点保留但不晋级。
5. **保留与回退**。对父版和候选做交错回放，记录波动。若两者差异落在重复测量波动内，结论写待确认。保存完整前沿和最终选点，防止无约束峰值替代满足门槛的最优点。

关联阅读：[QiMeng-KernelAgent](qimeng-kernelagent-plan-feedback.md) 用于选择结构改动，[RedRSI-Serve](redrsi-serve-scoped-memory.md) 用于决定验证时是否需要重启，[InferRSI](inferrsi-evidence-driven-optimization.md) 用于组织证据和实验记录。

# BestPracticesRSI

给定模型、硬件和业务负载，通过外部调研、本地复现与迭代优化，找到满足 SLA 的部署方案，并留下可重建的配方、测量证据和可复用经验。

**硬件先验收，优化有对照，结论可追溯。**

[提示词模板](template.md) · [开始新项目](OptimizationRSI/README.md) · [测试基准](benchmarks/README.md) · [整体框架](framework.md) · [Dashboard 使用说明](dashboard/README.md) · [硬件报告规范](dashboard/HARDWARE.md)

## Dashboard

打开 [在线 Dashboard](https://taishan1994.github.io/BestPracticesRSI/) 查看已发布的项目记录。首页默认展示 DeepSeek‑V4.1‑Flash，切换项目可查看 Qwen4、FA4、Kimi‑Linear Decode 等轨迹。下方截图为历史界面示例。

![Dashboard：优化趋势与逐轮记录](assets/dashboard-overview.png)

| 页面 | 可以查看什么 |
| --- | --- |
| 迭代优化 | 按项目、场景、状态和指标筛选；查看趋势、每轮改动、门禁判定及原始证据 |
| 测试基准 | 查看 B1–B4 的负载、并发、SLA 和运行说明 |
| 经验沉淀 | 按证据分类浏览知识，点击使用次数查看项目、轮次和具体做法 |
| 框架演进 | 查看 RSI 修改了什么、为什么修改、如何验证；分别展示 Git 提交和工作区变化 |
| 硬件报告 | 分析设备规格，比较算力、带宽、通信实测与官标，列出满载验证的材料缺口 |

<details>
<summary>展开查看经验沉淀页面</summary>

![Dashboard：经验与方法论](assets/dashboard-knowledge.png)

</details>

### 本地启动

在仓库根目录使用 **Python 3.10+**，Dashboard 无需安装第三方包：

```bash
python -m dashboard serve --host 0.0.0.0 --port 8765
```

本机打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，同局域网设备打开 `http://<运行服务机器的局域网IPv4>:8765`。默认监听 `0.0.0.0`；仅限本机访问时使用 `--host 127.0.0.1`。实时页面每 3 秒检查落盘记录；`Ctrl-C` 停止服务。更新 Dashboard 代码后，重启服务以加载新版本。

也可以导出独立的离线 HTML：

```bash
python -m dashboard check
python -m dashboard export --output dashboard/artifacts/dashboard.html
```

用浏览器打开生成的 HTML。离线文件需要重新导出才会更新；生成文件不纳入 Git。详细操作见 [Dashboard 文档](dashboard/README.md)。

## 从一个模型到一套可交付方案

```mermaid
flowchart LR
    T[冻结模型、硬件、负载与目标] --> H{硬件验收通过}
    H -->|通过| R[外部调研]
    H -->|异常或缺项| F[排查与复测]
    F --> H
    R --> B[复现并建立本地基线]
    B --> O[诊断、修改、筛选与配对确认]
    O -->|继续优化| O
    O --> A[交付配方、归档证据与清理]
    A --> K[沉淀经验、改进流程]
    O -.记录.-> D[Dashboard]
    H -.报告.-> D
    K -.知识与变更.-> D
```

完整架构、目录契约、预算与恢复机制见 [framework.md](framework.md)，[整体框架图 SVG](assets/framework.svg) 可单独查看。

| 阶段 | 负责什么 | 交付什么 |
| --- | --- | --- |
| 硬件验收 | 核对实际规格、算力、带宽及互联；项目必测项全部通过后继续 | 验收报告、原始结果、满载与异常复测证据 |
| DeepResearchRSI | 查证外部部署方案、版本边界和优化线索 | 来源、证据、主张、候选配方与待验证问题 |
| ReproduceRSI | 对齐目标机条件，复现方案并建立可比基线 | 锁定配方、本地测量与差异报告 |
| OptimizationRSI | 根据瓶颈逐轮提出假设、实施候选并确认收益 | 轮次记录、场景最优配方、失败边界与回滚方法 |
| 收尾与进化 | 归档可复现产物，提炼经验并回归验证流程修改 | 最终报告、知识卡、框架变更及清理记录 |

[DeepResearchRSI](https://github.com/taishan1994/DeepResearchRSI) 和 [ReproduceRSI](https://github.com/taishan1994/ReproduceRSI) 是独立维护的 GitHub 项目，本仓库的同名目录用于接入说明与适配。

当前已提供工作流文档、方法论、硬件验收技能、项目产物和可运行 Dashboard。跨阶段执行由 Agent 或操作者依照流程推进；Dashboard 读取记录，不负责调度 GPU、执行部署或自动晋升候选。

## 启动一个新项目

### 使用 Codex、Claude Code 等 harness

在 Codex、Claude Code 等 harness 中打开本仓库，直接参考 [template.md](template.md) 编写并发送任务提示词即可。填写任务目标、模型与硬件、测试方法、SLA、资源使用时间和其他约束；harness 会根据任务读取项目文档、相关技能和已有项目记录，按 BestPracticesRSI 流程推进，无需把整套框架文档复制进提示词。

模板中的场景、SLA 和时间是示例，使用时替换为本次任务条件，资源释放时间建议写明日期、时刻与时区。也可以在提示词末尾补充：

```text
请先阅读本仓库 README.md、framework.md 和目标项目的相关说明，
按需读取 skills 和知识库，先完成硬件验收，再推进复现与优化。
执行过程中同步记录 Dashboard、沉淀经验；框架改动另行记录。
```

### 流程中需要完成的步骤

1. **填写任务卡。** 按 [OptimizationRSI 新项目入口](OptimizationRSI/README.md) 创建 `task.yaml`，锁定模型和 tokenizer 版本、资源、请求协议、SLA、质量条件及预算。
2. **先验收硬件。** 执行 [GPU 硬件验收技能](skills/gpu-hardware-acceptance/SKILL.md)。项目必测项异常、待确认或未测时，记录阻塞原因，排查并复测。
3. **建立本地对照。** 查阅相关方法论和外部配方，对齐条件后复现；已有合格基线时核对其可比性并复用。
4. **执行优化循环。** 瓶颈证据 → 调度／计算／访存／通信／重叠分析 → 优化假设 → 局部验证 → 端到端确认 → 重新定位瓶颈。保留负例；研究检查点与已确认最优配方分开。
5. **交付与归档。** 保存报告、锁定配方、关键原始测量和回滚步骤。核验归档与引用后，清理可重建缓存、临时文件和已有校验副本的重复产物。

可直接使用下面的任务开场，再按入口文档补齐具体条件：

```text
为 projects/<硬件>/<模型> 执行 OptimizationRSI。
读取 task.yaml，按 framework.md 推进，首先执行硬件验收技能。
必测项通过后建立可比基线，再按预算逐轮优化和确认收益。
硬件报告、每轮结果、经验和框架修改按 Dashboard 契约落盘。
结束时交付可重建配方、最终报告和回滚说明，核验归档后清理。
```

### 流程如何与 Dashboard 联动

新项目首先参考 [Dashboard 数据填写指南](dashboard/DATA_GUIDE.md)，按统一模板接入、更新并验收自己的数据。

**流程执行 → 证据落盘 → 校验记录 → 页面刷新。**

| 何时记录 | 保存位置或入口 | Dashboard 展示 |
| --- | --- | --- |
| 硬件验收与复测后 | `projects/<项目>/hardware/reports/*.json`，使用 [硬件模板](dashboard/templates/hardware.json) | 规格、实测/官标及满载证据缺口；已有验收原文另列 |
| 每次筛选、重试或确认后 | 使用 [轮次模板](dashboard/templates/iteration.json)，执行 `dashboard record iteration` | 本次改动、实际指标、判定、证据及关联经验 |
| 使用已有知识后 | 在轮次的 `knowledge_uses` 填写知识路径和具体用法 | 知识使用次数、来源项目及轮次详情 |
| 提炼经验后 | 按分类归档 Markdown，在摘要后填写技术标签，并登记来源与证据 | 经验卡及关联轮次 |
| 修改 RSI 流程或技能后 | 使用 [变更模板](dashboard/templates/change.json)，执行 `dashboard record change` | 原因、影响文件、验证情况和关联轮次 |

填写模板后，使用以下命令创建记录；参数路径替换为实际文件：

```bash
python -m dashboard record iteration --input path/to/round.json
python -m dashboard record change --input path/to/change.json
python -m dashboard check
```

记录 ID 不覆盖，重试和后续确认使用新 ID。缺失指标填 `null`。相对差异仅在场景、比较协议和显式基线引用匹配时计算，不替代质量、SLA 或稳定性门禁。当前记录由 Agent 或操作者按契约填写。

硬件实测要求充分施压目标资源，保留递增负载扫描、稳定平台、至少三轮独立重复、全目标覆盖与稳态遥测。利用率 100% 不能独立证明打满；算力精度、稀疏、方向、设备数和带宽聚合口径必须与官标对齐。详细规则见 [硬件报告规范](dashboard/HARDWARE.md)。

## 如何判断优化是否成立

比较单位是 **模型版本 × 硬件资源 × 工作负载 × SLA**。改变卡数、模型变体或测量口径时另建比较组。

先通过质量、稳定性和 SLA 门禁，再比较有效输出吞吐：达标请求的输出 token 总数除以正式测量时长。正式时长包含尾部排空。固定输出长度的性能测试与自然结束的质量验证分别记录。

| SLA 档 | TTFT 上限 | TPOT 上限 |
| --- | ---: | ---: |
| InferX Base | 2 s | 70 ms/token |
| InferX Pro | 1.5 s | 50 ms/token |
| InferX Max | 1 s | 30 ms/token |

默认每个必测场景至少 95% 的请求同时满足两项 SLA；错误率与质量条件独立配置。确认默认至少三轮独立配对测量，并交替 A/B 顺序，报告收益区间。具体协议在任务开始前冻结，见 [评估与发布规则](framework.md#5-统一评估与发布)。

| 相对锁定基线的有效吞吐提升 | 评价等级 |
| --- | --- |
| 0%～不足 5% | 微小优化 |
| 5%～不足 10% | 有效优化 |
| 10%～不足 20% | 显著优化 |
| 20%～不足 30% | 领先优化 |
| 30%～不足 50% | 大幅领先 |
| 50% 及以上 | 卓越优化 |

负收益记为退化。等级不独立证明“最佳”：对外主张领先，仍需覆盖有竞争力的可比基线，且主场景收益区间下界达到 20%。外部报告值、局部 kernel 倍率和实验启动效率分别归档，不能替代本地服务收益。

## 可复用方法论

| 来源 | 适合参考的问题 |
| --- | --- |
| [华为昇腾 DeepSeek](knowledge/methodologies/ascend-deepseek-deployment.md) | 阶段成本、并行选择、部署计划与端到端分析 |
| [沐曦异构推理](knowledge/methodologies/metax-heterogeneous-pd-serving.md) | 异构 PD、阶段容量、KV 状态交接与故障恢复 |
| [SGLang 与蚂蚁 H20](knowledge/methodologies/sglang-antgroup-h20-deepseek.md) | MoE 专家均衡、通信计算重叠及 batch/MTP 调优 |
| [DaoCloud vLLM](knowledge/methodologies/daocloud-vllm-deepseek-v32-sla.md) | SLA 差距、同步开销及 PD/MTP 组合回归 |
| [Together Compiler 与 SGLang 热替换](knowledge/methodologies/persistent-engine-forward-hot-reload.md) | 常驻实验引擎、forward 替换、重捕图与恢复 |
| [智谱 Infra Agent](knowledge/methodologies/zhipu-infra-agent-dense-feedback.md) | 密集反馈、跨层归因与有适用条件的优化骨架 |
| [SEIS](knowledge/methodologies/seis-self-evolving-inference-systems.md) | 跨轮继承、研究检查点与评估审计 |
| [KDA Kernel Design Agents](knowledge/methodologies/kda-kernel-design-agents.md) | 算子任务契约、先规划后实现、候选谱系、验证加固 |
| [AKO Agentic Kernel Optimization](knowledge/methodologies/ako-agentic-kernel-optimization.md) | 轻量harness、逐shape评估、独立审计、跨轮档案与工具演进 |
| [WeaveProfiler](knowledge/methodologies/weaveprofiler-intra-kernel-profiling.md) | 算子内部流水线、异步发起/等待、插桩可信度与无探针确认 |
| [Weave](knowledge/methodologies/weave-routing-adaptive-moe.md) | MoE 真实路由回放、通信与计算 warp 调度、层级到服务验证 |
| [InferRSI](knowledge/methodologies/inferrsi-evidence-driven-optimization.md) | 冻结实验协议、独立最终复测、优化器对照与证据交付 |
| [Armil](knowledge/methodologies/armil-verifiable-infrastructure-rsi.md) | 独立算子参考、候选晋升与回滚、跨轮数值完整性 |
| [TokenSpeed / Kimi K3.1 Pro](knowledge/methodologies/tokenspeed-kimi-k31-sparse-attention.md) | 稀疏 MLA 索引归因、KVP/DCP 容量与通信权衡、AgentX 对照 |

外部方法先作为候选依据。经过目标机可比测量与门禁确认后，再沉淀为注明适用条件的项目经验。

## 仓库导航

```text
BestPracticesRSI/
├── framework.md             # 完整工作流、契约与评估设计
├── dashboard/               # 观察台、记录命令、模板与硬件报告规范
├── OptimizationRSI/         # 新项目入口
├── DeepResearchRSI/         # 独立调研项目的接入说明
├── ReproduceRSI/            # 独立复现项目的接入说明
├── skills/                  # 硬件验收等技能及脚本
├── knowledge/               # 方法论、确认经验、失败与假设
├── core/                    # 核心框架目录及已落盘的演进记录
├── policies/                # 策略目录
├── projects/                # 按项目保存配方、测量、证据与报告
├── docs/updates/            # 每日更新记录
├── assets/                  # 框架图与界面截图
└── tests/                   # 软件与数据契约验证
```

### 项目与证据入口

- **Kimi-Linear Decode / RTX PRO 6000**：[算子归档与复现](projects/pro6000_KLD/README.md) · [外部榜单复测经验](knowledge/methodologies/external-kernel-score-reproduction.md)
- **DeepSeek-V4.1-Flash / PRO 6000**：[四卡优化结项](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/README.md) · [确认经验](knowledge/confirmed/dsv41-sm120-tp4-optimization-and-measurement.md)
- **FA4**：[PR 测试归档](projects/FA4/archive/2026-11-23/README.md) · [算子测量与归档经验](knowledge/confirmed/fa4-sm120-operator-measurement-and-archiving.md)
- **B300 / Kimi-K3.1-Pro**：[项目与调研入口](projects/b300_kimi31pro/README.md)；部署实验状态以项目实际记录为准。

### 软件验证与更新记录

最新发布见 [2026-12-10 更新记录](docs/updates/2026-12-10.md)。

```bash
python -m unittest discover -s tests -p "test_dashboard*.py"
python -m dashboard check
```

软件检查验证页面与数据契约，GPU 性能结论由目标机证据支持。[Dashboard 验证记录](dashboard/VALIDATION.md) · [2026-12-03 更新](docs/updates/2026-12-03.md) · [2026-12-04 更新](docs/updates/2026-12-04.md)

# OptimizationRSI 新项目入口

在本仓库打开一个 Codex 聊天，填写下面的任务卡并发送启动指令。当前入口是一套由 Codex 或操作者执行的工作流，部署和压测使用项目提供的脚本与目标机环境。

## 1. 建立任务卡

把模板保存为 `projects/<硬件标识>/<模型标识>/task.yaml`。同一硬件的 PCIe 拓扑、NUMA 和 P2P 等探测结果放在 `projects/<硬件标识>/hardware/`。模板中的 `null` 表示待确认。开跑前补齐关键条件并冻结任务卡，形成可对照的测量协议。

```yaml
schema_version: 1
model:
  repository: null
  revision: null
  weight_variant: null
  quantization: null
  tokenizer_revision: null
  chat_template: null
hardware:
  gpu_model: null
  gpu_count: null
  inventory_ref: null
  acceptance_ref: null   # 硬件验收报告路径，项目必测项全部通过后继续
  resource_limits: null
workload:
  primary_scenario: null
  benchmark_profile: null # 例如 B2@1；多套基准可用 YAML 列表
  matrix_ref: null       # 输入/输出长度、到达率或并发、缓存、预热与计时规则
  seeds: []
acceptance:
  sla_tier: null         # InferX Base、InferX Pro 或 InferX Max
  min_sla_pass_rate: 0.95
  max_error_rate: null
  quality_spec_ref: null # 质量下限、相对基线容差、长上下文和 Tool Calling 要求
baseline:
  local_baseline_id: null
  selection_rule: null
budget:
  max_gpu_hours: null
  max_wall_clock_hours: null
  max_candidates: null
  confirmation_gpu_hours: null
  max_rounds_without_gain: null
  minimum_gain_pct: null
```

`matrix_ref` 和 `quality_spec_ref` 指向项目内 `benchmarks/` 和 `quality/` 下的文件。已有可用部署时，可额外提供配方路径、镜像 digest 和压测命令。已有本地基线时，填入运行 ID 并提供可追溯的配方与测量记录。

任务指定「基准 1–4」时，从 [测试基准模块](../benchmarks/README.md) 选择对应版本，并在 `matrix_ref` 指向的项目文件中冻结实际命令、选定场景和运行参数。各基准按自己的负载和延迟口径分别验收。

## 2. 发送启动指令

替换下面的项目路径，再发送整段指令。

```text
为 projects/<硬件标识>/<模型标识> 执行 OptimizationRSI。
从该目录的 task.yaml 读取目标、验收条件和预算，按 framework.md 的优化循环执行。
首先执行 skills/gpu-hardware-acceptance/SKILL.md，对项目所用硬件完成验收。
报告及原始证据保存到 projects/<硬件标识>/hardware/acceptance/<节点标识>-<时间>/，更新 task.yaml 的 hardware.acceptance_ref。
项目必测项全部通过后，才继续调研、复现和优化。异常、待确认或未测时阻塞任务，排查并复测通过后继续。
硬件通过后检查任务卡和已有基线的可比性。已有合格基线就复用，否则先建立本地基线。
读取 knowledge/methodologies/ascend-deepseek-deployment.md，结合目标机实测剖析，在 reports/optimization-plan.md 写出阶段成本、部署与并行候选、首轮瓶颈假设及验证方案。
涉及 PD 分离、异构设备或分层 KV 缓存时，再读取 knowledge/methodologies/metax-heterogeneous-pd-serving.md，补齐阶段容量、KV 兼容契约、瞬时容量和故障恢复验证。
涉及 MoE、专家均衡、通信计算重叠或 batch/MTP 调优时，读取 knowledge/methodologies/sglang-antgroup-h20-deepseek.md，选择对应的负载、迁移、kernel 与分档 SLA 对照实验。
遇到 SLA 不达标、同步/日志开销或 PD/MTP 组合故障时，读取 knowledge/methodologies/daocloud-vllm-deepseek-v32-sla.md，用 profile 定位并设计最小复现、修复回归和端到端验证。
需要外部方案时接入 DeepResearchRSI 查证配方，再用 ReproduceRSI 在目标机验证。
每轮严格执行：瓶颈证据 → 调度／计算／访存／通信／重叠分析 → 优化假设 → 局部验证 → 端到端确认 → 重新定位瓶颈。按 OptimizationRSI/templates/bottleneck-analysis.md 保存 diagnosis-before.md 和 diagnosis-after.md；五个方向均填写证据或不适用原因，MFU/MBU及算子效率保留可核查口径，未测不补值。以请求关键路径选候选，局部改进仍需通过质量、SLA、稳定性和配对收益门禁。每次确认后检查瓶颈转移，再决定下一轮。轮次 evidence 引用前后诊断、原始profile和测量记录。
需要细粒度算子流水线诊断时，可参考 knowledge/methodologies/weaveprofiler-intra-kernel-profiling.md，按 OptimizationRSI/templates/profile-evidence.md 验证观测可信度，正式收益用无探针实例确认。实验身份、独立最终复测及结果交付可参考 knowledge/methodologies/inferrsi-evidence-driven-optimization.md；方法参考不自动执行上游工具。
瓶颈指向算子实现时，可参考 knowledge/methodologies/kda-kernel-design-agents.md 和 knowledge/methodologies/ako-agentic-kernel-optimization.md，按 OptimizationRSI/templates/operator-optimization.md 建立契约、计划、真实workload与独立审计，保留父候选和失败原因；算子筛选胜出仍需引擎命中、质量/SLA及端到端确认。
阅读 knowledge/methodologies/zhipu-infra-agent-dense-feedback.md，按可反驳假设选择最小诊断，保存正确性差分、系统时间线或性能证据。
阅读 knowledge/methodologies/seis-self-evolving-inference-systems.md，每轮保存代码身份、父检查点、证据和恢复步骤，下一轮核对后继承。研究检查点与已确认最优分开；锁定评估版本，发现评测漏洞时独立修订并重跑基线与候选。
新项目接入时先读 dashboard/DATA_GUIDE.md，按指南建立轮次记录与trajectory.json或chart-groups.json。统一轮次横轴、指标纵轴，逐点说明实际优化操作，完整展示Prefill/Decode，同配置测点归并并避免图过多。框架演进明确哪个项目推动了哪个框架的什么改变；同步核对场景筛选、分页、证据和实时/离线页面。修改Dashboard代码后主动重启本地服务并验证。
每轮按 dashboard/templates/iteration.json 填写真实观测，通过 python -m dashboard record iteration --input <记录.json> 落盘；缺失指标填null，不把筛选观测标为已确认。经验引用knowledge路径，框架自身改动另按dashboard/templates/change.json记录原因、文件与验证，并从轮次引用变更ID。

实际应用了经验、知识或方法论时，同时在 `knowledge_uses` 填写 `ref`（文档路径）与 `usage`（用于解决什么问题、具体怎么用）。未应用时留空。看板会自动统计使用次数并链接到项目和轮次，无需手动改计数。
使用 python -m dashboard serve --port 8765 观察记录，或 python -m dashboard export 导出离线HTML。Dashboard只读，不会启动部署或自动接受候选。
关键输入或目标机缺失时，在 reports/ 记录缺口和恢复条件。
达到停止条件后生成最终报告、部署与回滚说明和独立项目经验文档。按优化项写明有效、无收益、退化或证据不足，并保留量化对照与可复用条件。交付前按[项目结项归档清单](../framework.md#项目结项归档清单)核对经验入口、来源轮次、证据和看板。
```

## 3. 检查每个阶段的产物

| 阶段 | 开始条件与动作 | 到哪里看结果 |
| --- | --- | --- |
| 硬件验收 | 首先执行 GPU 硬件验收技能。按项目需求确定必测项，全部通过后才进入后续阶段。必测项异常、待确认或未测时记录阻塞原因并复测。已有基线同样执行检查。 | 硬件目录的 `acceptance/`，任务卡的 `hardware.acceptance_ref` |
| 建立对照 | 已有基线的实际环境、负载和指标口径须与任务卡一致。已有配方时直接本地实测。只有模型和硬件时，先调研并复现可执行配方。 | `configs/`、`runs/`、`reports/` |
| 筛选候选 | 有可部署、通过质量门禁的配方后，针对实测瓶颈，每轮优先改一个因素。先做冒烟和短压测，记录失败和淘汰原因。 | `configs/`、`runs/` |
| 确认收益 | 筛选通过后，用相同请求和资源与当前最优、锁定基线做配对测量。通过 SLA、质量、稳定性和收益门禁后更新对应场景的最优方案。没有合格基线时，首次达标结果只报告绝对指标。 | `runs/`、`reports/` |
| 收尾归档 | 达成目标、预算用尽或达到停止条件后，汇总适用范围、已验证结果、重建与回滚步骤。按 [主流程分类与标签规则](../framework.md#44-跨项目的改进循环) 沉淀可复用经验。先核验归档及引用，再清理可重建的缓存、临时文件和已有校验副本的重复产物。 | `reports/` 中的最终报告、发布清单和清理记录，以及分类后的知识文档 |

### 自然结束负载的性能对照

记录 EOS 设置、最大输出 token 数、实际总输出 token 数、输出长度分位数和达到上限的请求数。客户端如果返回结束原因，同时记录各原因的计数。仅从输出长度可以确认请求是否达到上限，实际结束原因以客户端记录为准。

整卡吞吐使用总输出 token 数除以测量窗口秒数。请求级速度注明采用端到端时间还是首 token 后时间，以及使用均值还是中位数。比较同一批请求的不同配置时，同时报告两边的实际输出长度。外部报告缺少上限或速度定义时，在数值旁注明缺失项。

### 带延迟阈值的并发搜索

记录每个并发点的实际输入输出长度、请求数、缓存状态和延迟统计方式。根据任务卡的延迟条件标记达标点，从达标的实测点中按目标吞吐选择成绩，并保留越线点供诊断。报告分别给出最佳达标吞吐所在并发、最高实测达标并发和越线测点。二分筛选须注明跳过的边界测点。当最佳吞吐和最高达标并发出现在两个点时，独立复验应同时覆盖两个点。

若基准和候选的最高达标点位于不同并发，还需给出相同并发的配对观测。对候选进行独立复验时，每对使用相同种子及请求序列，各对使用不同种子，并记录服务重启和运行顺序。汇总各对吞吐比及范围，逐对报告原延迟条件的达标情况。

使用闭环客户端时，首批并发请求会同时提交，后续请求随空出的槽位补入。排查尾延迟或边界越线时，可以按提交顺序分别复算首批和后续请求的 TTFT、TPOT 及样本数。正式门限继续使用同一次测量的完整请求集。

比较容器时，命令行保留参数顺序，环境变量按变量名和值比较，并检查重复变量名。核对运行时生效参数时，读取引擎初始化记录。候选启动后测量前中断时，续测前核验两侧容器身份、客户端哈希、原有逐请求记录与种子，并记录重启和测量次序。

上游接入说明见 [DeepResearchRSI](../DeepResearchRSI/README.md) 和 [ReproduceRSI](../ReproduceRSI/README.md)。完整流程见 [架构设计](../framework.md)。

轮次、经验和框架演进可通过 [Dashboard](../dashboard/README.md) 查看。首次使用先复制模板，记录实际结果；UI 的显示状态不替代项目验收。

硬件检查细则见 [GPU 硬件验收技能](../skills/gpu-hardware-acceptance/SKILL.md)。节点、GPU 集合、拓扑、驱动或关键资源配置变化后，先重新验收受影响项，再恢复后续流程。

硬件验收通过后参考 [昇腾 DeepSeek 部署方法论](../knowledge/methodologies/ascend-deepseek-deployment.md) 编写首轮优化计划。现有硬件验收技能适用 NVIDIA，昇腾项目需要适配 NPU 工具并完成必测项验收。

涉及 PD、异构运行时或分层 KV 缓存时，参考 [沐曦异构推理方法论](../knowledge/methodologies/metax-heterogeneous-pd-serving.md)，在优化计划中增加阶段容量、交接契约和容量恢复检查。沐曦设备的硬件验收同样需要对应后端工具适配。

MoE 部署及优化参考 [SGLang 与蚂蚁 H20 方法论](../knowledge/methodologies/sglang-antgroup-h20-deepseek.md)，补充专家亲和性、异步迁移、通信计算重叠、kernel 消融和 batch/MTP 的 SLA 曲线。

SLA 差距及功能组合排查参考 [DaoCloud vLLM 方法论](../knowledge/methodologies/daocloud-vllm-deepseek-v32-sla.md)，补充 kernel 形状、同步与观测开销、PD/MTP 回归和端到端容量验证。

需要反复测试 forward/kernel 候选时，参考 [常驻引擎与 forward 热替换方法论](../knowledge/methodologies/persistent-engine-forward-hot-reload.md)，先验证引擎适配与状态恢复，再复用权重、替换 forward 并重捕图。该方式用于兼容的计算修改，不能替代 allocator、connector、拓扑等变更的新实例对照；晋升仍需干净实例复现。

诊断与经验沉淀参考 [智谱密集反馈方法论](../knowledge/methodologies/zhipu-infra-agent-dense-feedback.md)；跨轮交接和评估回归参考 [SEIS 方法论](../knowledge/methodologies/seis-self-evolving-inference-systems.md)。两者提供工作流约定，不会自动启动 Agent、部署或改变项目验收阈值。

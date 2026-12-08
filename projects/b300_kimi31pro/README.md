# B300 / Kimi-K3.1-Pro

本项目用于 Kimi-K3.1-Pro 在 B300 上的部署与 PD 分离实验。

后续 PD 实验的单机对照方案见 [KSEO 单机聚合部署与测试基线](references/kseo-single-node-baseline.md)。该文档固定上游版本，记录单机 Dynamo → vLLM → Mooncake 的候选参数、启动顺序、缓存复用与业务测试方法，以及 PD 对比的控制条件和结果表。

两机实测使用 003、004 节点，共 16 张 NVIDIA L20D。见 [硬件验收](hardware/acceptance/rsi20261203-c20/report.md)、[AgentX C20 拓扑对比](reports/topology-comparison.md) 和 [原生 vLLM 1P1D 调优](reports/optimization-results.md)。复跑按 [三组实验协议](benchmarks/experiment-protocol.md) 冻结模型、镜像、负载和资源。

续轮对比双 TP8 和原生 vLLM 1P1D 的最大达标并发。并发搜索、均值 SLA 和吞吐拐点统计见 [AgentX 并发拐点实验](benchmarks/concurrency-search-20261204.md)。

四机实验对比四个独立 TP8 与原生 vLLM 2P2D，测点、缓存与 RoCE 遥测见 [四机对比报告](reports/four-node-pd-comparison.md)。

[2026-12-03 B300 / GB300 PD 外部调研](research/2026-12-03-pd/REPORT.md) 包含 vLLM/Dynamo 与 SGLang 路线、原始配方的版本差异、优化候选和复现前的证据缺口。来源、证据与主张按 DeepResearchRSI 契约归档。

[国际扩展调研与实验清单](research/2026-12-03-international/REPORT.md) 补充 TensorRT-LLM、llm-d、FlashStates、kern Decode 插件、海外服务商与 AMD 经验，区分可运行配方、作者实测和迁移假设。附同预算聚合/PD 对照、完整状态缓存、缓存感知路由、NIC 映射、投机及融合算子的 E00–E10 实验计划和公开汇总数据复算脚本。

[vLLM / SGLang issue、PR 与官方博客分析](research/2026-12-03-upstream/REPORT.md) 审读 23 个上游条目与 7 篇 LMSYS/vLLM/SGLang 官方博客，记录合并、关闭、开放及草稿状态、版本边界、补丁静态审读和反例。补充 U01–U08 验证清单，历史调研中的四组规划以当前 [三组实验协议](benchmarks/experiment-protocol.md) 为准；重点核查 AttnRes、KDA checkpoint、草稿前缀命中、NIXL backoff、packed planner 与 specialized decode。

[常驻引擎与免重启实验补充](research/2026-12-03-hot-reload/REPORT.md) 核实 SGLang Draft PR #53817 与 Together Compiler 论文，区分实验启动效率和服务吞吐；当前插件尚未验证本项目 Kimi PD/DCP/DSpark 组合。通用执行 loop 已加入知识方法论和整体框架。

后续逐轮优化可结合 [智谱密集反馈](../../knowledge/methodologies/zhipu-infra-agent-dense-feedback.md) 定位阶段与提交路径瓶颈，结合 [SEIS](../../knowledge/methodologies/seis-self-evolving-inference-systems.md) 保存可核查的研究交接包。外部方法不改变本项目硬件门禁、三组对照、AgentX C20 和归还资源要求。

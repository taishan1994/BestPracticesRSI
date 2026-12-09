# InferRSI：冻结协议、独立复测与优化器对照

状态：外部方法论与本框架适配设计，2026-12-09。未安装或执行上游InferRSI实验。

## 来源与版本边界

本轮阅读以下官方资料：

- [InferMatrixLab/InferRSI README](https://github.com/InferMatrixLab/InferRSI)：引擎优化外循环与优化器改进内循环。
- [模块架构](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md)：Knowledge、Harness、Benchmark与Apps职责。
- [优化流程](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/optimization-workflow-unification.md)：协议、诊断、候选、执行、判定及final。
- [优化效率对照](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/benchmarks/benchmark-comparison.md)：知识开关/检索策略的配对实验。
- [结果交付](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/result-delivery.md) 与 [Dashboard](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/dashboard.md)：结果身份、证据和只读展示。

上述是2026-12-09读取的main文档，未固定提交SHA；正式复现前须锁定源码和依赖。它与本仓库早先参考Dashboard的 `45b11dbbcb39f9c39bac40a36da1141814976f59` 是不同取证范围，不能将旧版本当成当前全功能证明。

## 主要思想

Agent负责理解任务和修改实现；Harness保存明确提供的协议、管理预算并执行评估；Benchmark提供任务和专用规则；Knowledge提供带来源的资料。自然语言目标不会自动变成充分的质量门禁。[架构说明](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md)

外循环在冻结协议下比较候选与基线，最后使用留存版本独立复测；内循环通过知识开关等配对优化实验评估优化器本身，而不是只统计知识条目数量。[README](https://github.com/InferMatrixLab/InferRSI)、[对照说明](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/benchmarks/benchmark-comparison.md)

结果导出与实际执行分开；历史通过、当前证据可核查、最终复测完成和交付可接受也不是同一事实。缺失final不能由搜索中的最好成绩代替。[结果交付契约](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/result-delivery.md)

## 本框架采用的外循环

以下为本仓库的操作映射，不是对上游CLI或控制器的直接集成。

| 本项目阶段 | 固定或提交什么 | 应核对的结果 |
| --- | --- | --- |
| 准备 | 硬件验收、模型与源码身份、workload、质量脚本、性能字段/单位、SLA、预算 | 条件明确且可以执行，缺项不猜测 |
| 基线 | 配方、代码哈希、质量与正式测量 | 目标机上实测且可比，不能借用外部图表的分母 |
| 诊断 | 前后时间线、五向分析、瓶颈与证据 | 从关键路径形成可反驳假设 |
| 每轮候选 | 实际变更、多文件身份、父版本、命令和结果 | 质量/SLA/稳定性/收益按冻结协议判定 |
| 独立确认 | 留存的场景最优代码和配方，干净实例配对复测 | 正式结果绑定同一候选，而非当前工作区任意修改 |
| 交付 | 版本、配方、指标、验证、成本、回滚与证据索引 | 完成情况、改进情况、缺口和原件可用性分别报告 |

继续使用本框架“瓶颈证据→五向分析→假设→局部验证→端到端确认→重新定位”闭环，借鉴InferRSI的身份冻结和独立复测。普通业务优化与题库benchmark可以共用证据结构，但各自质量规则和业务含义不混用。

### 候选身份比文件名更重要

提交候选时保存源码/配置快照或足以重建的精确版本和哈希。确认、报告和Dashboard应指向同一份身份。测试后再编辑代码，就形成新候选，不能继续沿用旧成绩。仅有文件名、聊天摘要或“当前最优”标记不足以证明测试对象一致。

### 搜索结束与实验成功分开

预算用尽可能意味着流程结束，但不意味着候选通过。分别写明停止原因、完成了哪些验证、有没有合格候选、独立确认结果与证据缺口。基线被保留时也不能在未完成最终验证前自动填“提升0%”。这类语义应作为报告规则，而不是由曲线最后一个点推断。

## 评价RSI自身：可选的内循环实验

当目标是判断某方法库、技能或检索策略是否改善了优化过程时，可设计独立的对照任务；这不把每轮知识检索改成强制步骤。

1. 冻结相同任务、基线、验收、硬件资源和预算，指定知识开/关或旧/新策略。记录实际模型/harness版本与输入上下文，不把请求配置当成已验证的运行事实。
2. 每一侧都执行完整的优化过程，产生自己的候选和独立确认。对同一个预写候选多测几次，不能回答“这个优化器更会优化吗”。
3. 默认串行，交替对照顺序；需要多个Agent或独立设备时按既有授权与资源安排执行，不因阅读方法论自动派发。
4. 按任务与配对轮次报告合格方案发现率、最终收益、时间、GPU消耗、失败成本和可取得的token用量。来源不明的成本留空，不能由墙钟时间推算。
5. 样本不足时只报告有限观察；保留失败与未完成任务，不能只选择产生提升的一侧或反复重试到成功。

本仓库尚未实现这样的自动对照执行器。当前可通过任务文件、运行证据和报告手工完成，达到可重复条件后再考虑工具化。

## 知识、框架演进与观测分层

经验卡保留来源、适用条件、反例及证据。工具/策略修改另写框架演进，注明哪个项目暴露了什么问题、修改哪个模块和如何回放验证；模型性能变好并不自动证明知识系统或harness变好。

Dashboard只读取已保存记录，支持轮次/指标/操作与证据互相追溯；导出HTML不会执行缺失实验，也不会补造验证结果。[上游Dashboard说明](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/dashboard.md)

本仓库继续采用自己的 [Dashboard数据契约](../../dashboard/DATA_GUIDE.md)，不把InferRSI的JSON直接放入本地轮次目录。接入外部运行时，应先保留原件，再显式转换项目、轮次、协议、指标单位、判定和证据身份；不支持或未取得的字段保留缺口。

## 与WeaveProfiler、KDA和AKO配合

[WeaveProfiler](weaveprofiler-intra-kernel-profiling.md)提供细粒度诊断方法；[KDA](kda-kernel-design-agents.md)和[AKO](ako-agentic-kernel-optimization.md)组织算子候选；InferRSI提供冻结协议、独立确认、优化器对照与结果交付的参考。项目仍以端到端质量和SLA确认服务收益，不能把算子加速或profiler有效当作服务任务已完成。

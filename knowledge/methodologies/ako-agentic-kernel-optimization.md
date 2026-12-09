# AKO：薄harness、算子跨轮档案与独立审计

状态：外部方法论与本仓库适配设计，2026-12-08。未安装AKO技能、未启动外部Agent或GPU实验。

## 来源与版本范围

- [官方项目页](https://tongminglaic.github.io/AKO/) 与 [AKO技术报告](https://tongminglaic.github.io/AKO/assets/ako-tech-report.pdf)：本轮阅读报告正文§1–4及参考文献，共4页。
- [AKO4ALL README](https://github.com/TongmingLAIC/AKO4ALL)：单算子入口与评估方式。
- [AKO4X README](https://github.com/TongmingLAIC/AKO4X)、[闭环说明](https://github.com/TongmingLAIC/AKO4X/blob/main/docs/closed-loop.md)、[benchmark迁移说明](https://github.com/TongmingLAIC/AKO4X/blob/main/docs/porting.md)。

本轮取证为上述网站及主分支文档的2026-12-08快照，未锁定提交SHA。正式运行须锁定代码、依赖、评估器与数据版本。旧称“SVO”已由用户更正为AKO，不将无关同名项目纳入知识。

## 原始方法及边界

AKO是围绕既有coding agent构建的任务专用harness，不训练模型，也不修改通用Agent底座。AKO4ALL面向单算子原地优化；AKO4X提供每轮隔离环境、算子档案及可选的harness共演化。[项目页](https://tongminglaic.github.io/AKO/)、[技术报告](https://tongminglaic.github.io/AKO/assets/ako-tech-report.pdf)

AKO4X区分单会话、固定harness的多轮优化、以及证据门禁下的harness修改。共演化不允许评分、任务身份和基线规则随奖励一起漂移。报告的主要实验是B200/特定CUDA栈，包含GEMM没有胜过专家的负例；不能据此宣称当前所有版本、所有硬件都优于KDA。[技术报告](https://tongminglaic.github.io/AKO/assets/ako-tech-report.pdf)

算子档案记录候选、基线环境和失败陷阱；硬件、workload或基线来源变化需检查基线失效。适配新benchmark仍要遵守其数据与评分契约，并非“替换名称即可通用”。[闭环说明](https://github.com/TongmingLAIC/AKO4X/blob/main/docs/closed-loop.md)、[迁移说明](https://github.com/TongmingLAIC/AKO4X/blob/main/docs/porting.md)

## 本仓库如何采用

以下是本框架的适配约定，不是已经实现的AKO运行器。

### 1. 按任务规模选择组织方式

| 当前需求 | 采用的方法 | 本仓库的产物 |
| --- | --- | --- |
| 修一个明确热点 | 参考AKO4ALL，把算子、输入、reference与benchmark准备好，给harness直接可用的工具 | 算子契约、执行计划、候选与局部报告 |
| 长期优化一个算子 | 参考AKO4X，每轮使用隔离状态，继承持久档案而非仅依赖聊天摘要 | 固定任务身份、父候选、逐shape结果、失败知识及恢复说明 |
| 改进优化工具本身 | 将算子修改和harness提案分开评估 | 框架变更记录、独立回放与版本发布 |

默认由当前harness顺序执行；阅读多Agent架构不自动授权启动子Agent、云GPU或远程作业。确需运行上游工具时，在独立工作区按任务范围适配，不将其主仓库覆盖到当前项目。

### 2. 让工具提供反馈，避免用结论代替实验

从真实服务trace选workload，建立可直接调用的正确性、计时、profiling入口。Agent可在任务约束内选择CUDA、Triton、CuTe DSL等实现路径；语言或库调用约束在契约中事先说明。

反馈包至少包含：失败输入身份、错误位置与容差、实际执行路径、逐shape时延、设备与编译环境、profile摘要、候选代码哈希和剩余预算。目标是让下一轮能够区分原因，而不是堆积无关联日志。

### 3. 基线新鲜度与实验对称性

本项目开始时在目标GPU上实测reference/专家基线，不能直接复用网页、其他GPU或旧CUDA环境的分母。重启或环境变化后核对版本与缓存身份；需要重建比较组时保留旧组及原因，不能静默覆盖累计收益分母。

每个workload使用相同输入身份、计时边界、图模式、预热和重复方法比较；保留失败和退化场景。聚合方式、权重及允许失败策略事先冻结；若契约要求全矩阵通过，就不能只报告成功子集。同步报告编译/启动成本与稳态性能，不把二者混成同一种加速。

### 4. 独立审计“快”是否来自真实工作

官方项目特别强调新输入、固定指针改值、隔离正确性与计时，防止缓存或图捕获残留制造假提升。[项目的验证讨论](https://tongminglaic.github.io/AKO/#reward-hacking)

本框架据此将以下实验写入 [算子任务模板](../../OptimizationRSI/templates/operator-optimization.md)：

- 固定tensor地址改变内容，检查输出是否正确变化；不同地址同数值也要一致。
- graph capture后换输入再replay，排查只在捕获时执行的工作或stale output。
- 正确性和计时两条入口覆盖同一真实实现，不能让快路径逃过验证。
- 不同请求、变长边界、尾块、极值与有状态算子的提交/回退/重置都要按契约覆盖。
- 性能基线不自动充当数学golden；数值容差来自模型契约，不能为候选放宽。

独立审计指独立输入与核对路径，不要求一定增加另一个Agent。当前仓库尚未自动实现整套审计服务，执行者须提供命令及结果。

### 5. 跨轮记忆与框架演进分层

项目 `kernels/<算子>/` 保存源码、父子关系、逐shape性能、适用条件和 `traps.md`。失败陷阱必须关联证据与版本，过时结论保留修订依据，不传播为永久规则。

算子胜出后，单独提出技能/工具改进：哪个项目暴露什么缺口、修改哪个框架文件、预期行为、回放证据及回滚版本。评估器规则变更按框架独立版本治理，不能在同轮优化中修改自身评分依据。只形成泛泛经验、没有实际证据的提案先保留为假设。

## 接回服务优化与Dashboard

AKO提供局部算子候选，最终仍回到：**瓶颈证据 → 五向分析 → 假设 → 局部验证 → 端到端确认 → 重新定位瓶颈**。

新kernel必须证明引擎实际命中、状态与数值语义满足要求，且在项目请求与资源协议下改善目标。针对本仓库的MoE、GDN/KDA等，不能仅依据一个batch或固定shape的局部成绩宣布完整服务晋升。

Dashboard轮次记录具体操作、局部和服务结果及证据；框架演进另填 `source_project`、`frameworks`、原因和验证。算子收益与框架改进不是同一条成功记录。参见 [数据指南](../../dashboard/DATA_GUIDE.md) 和 [KDA方法](kda-kernel-design-agents.md)。

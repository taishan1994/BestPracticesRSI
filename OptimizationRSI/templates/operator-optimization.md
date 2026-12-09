# 算子优化任务契约

填写真实内容，保存到项目 `kernels/<算子>/contract.md`。参考 [KDA](../../knowledge/methodologies/kda-kernel-design-agents.md) 和 [AKO](../../knowledge/methodologies/ako-agentic-kernel-optimization.md)，但不自动安装或运行上游工具。

## 任务与瓶颈

- 项目、算子、调用位置、代码版本、父候选：
- 端到端关键路径证据、调用次数/耗时及shape分布：
- 硬件验收、目标GPU/资源、编译与运行时版本：
- 优化目标、局部目标、质量/SLA与预算/停止规则：

## 输入输出和合法语义

- shape、stride、layout、dtype、对齐及别名/原地更新约束：
- mask、尾块、变长、边界与空输入的合法范围：
- 状态初始化、读写、提交/回退、重放和请求间重置：
- 正确性reference、容差及依据；性能基线与计时协议：
- 允许的语言、依赖、库调用、近似与明确禁止的捷径：

## workload矩阵与验证入口

| 场景身份 | 输入来源与哈希 | 代表shape/范围 | 预期覆盖 | reference/候选命令 | 计时/误差/证据路径 |
| --- | --- | --- | --- | --- | --- |
| 待填写 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |

先在少量shape筛选不改变最终全矩阵要求。确定聚合、权重与失败策略，报告退化和不适用项；缺乏本地专家基线时明确缺口。

对路由或数据依赖分派算子，优先按实际执行分布选择回放样本。MoE 可记录真实请求行、CUDA Graph 物理行、每专家路由数和 GPU 对齐行数，先验证按路由重算的对齐结果，再按填充程度抽取代表样本。回放结果注明哪些张量来自服务、哪些是合成输入，并分别报告上下投影耗时与误差。对有效 FLOP、图填充和专家对齐使用各自的分母。 [Qwen4 实测案例](../../projects/pro6000_qwen3_35b_a3b/reports/moe-fp8-r21-routing.json)

## 反伪优化检查

- 新随机输入、固定指针换值、换地址同值：命令/结果/不适用原因。
- 捕获后换输入再重放、连续请求和状态重置：命令/结果/不适用原因。
- 真实模型trace、边界/极值、状态误差及完整输出检查：命令/结果/不适用原因。
- 源码/执行路径审读：是否绕过计算、计时、必要写回或契约约束。
- profiler观察及正确性/计时模式的一致性：

## 候选与交付

- 计划草案、可执行计划与失败分支：
- 候选ID、父版本、源码哈希、构建参数和逐shape结果：
- 内核开销、资源代价、MFU/MBU或算子效率的可核查口径：
- 干净实例重建、引擎命中与fallback、端到端质量/SLA/收益确认：
- 当前瓶颈变化、保留/拒绝理由与下一轮：
- Dashboard轮次ID、知识引用、独立框架变更及归档清单：

大体积profile和原始输入默认留在适当存储，提交代码、必要小型报告与校验索引；未测项不补值。

需要算子内部时间线时，参考 [WeaveProfiler方法](../../knowledge/methodologies/weaveprofiler-intra-kernel-profiling.md) 并填写 [profiling证据](profile-evidence.md)；独立最终复测和结果身份参考 [InferRSI方法](../../knowledge/methodologies/inferrsi-evidence-driven-optimization.md)。

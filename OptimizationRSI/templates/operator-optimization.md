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

按批大小派发算子时，记录服务的调度 token 数与算子实际收到的 CUDA Graph 填充尺寸。通过时间线核对主路径及草稿路径各自的物理形状，再对照局部回放确定派发范围。将通过正确性、耗时比较和正式派发核验的形状写入候选证据。 [Qwen4 HC Decode 形状](../../projects/pro6000_qwen3_35b_a3b/reports/hc-up-gate-decode-shape-evidence.json)

验证访存调参时，按实际调用形状分别报告大批次与稳态 Decode。挑选包含分页间接寻址和代表性局部性的输入，交错计时原始二进制、同工具链重编基线和候选。记录每种形状的输出一致性与回退条件。切换分片或合并方式时，另外记录浮点归约顺序变化及引起的输出差异。 [Qwen4 QSA 回放](../../projects/pro6000_qwen3_35b_a3b/reports/qsa-cake-sm120-kv-locality.json)

分析通用 GEMM 热点时，记录 CPU 算子输入形状并用跟踪关联 ID 对应 GPU 发射。报告时长归因覆盖率，保留无法直接关联的 CUDA Graph 发射，并用相邻核、启动配置、模型权重和代码核验候选调用点。 [Qwen4 GEMM 形状](../../projects/pro6000_qwen3_35b_a3b/reports/gdn-qkvz-r26-gemm-shapes.json)

GEMM 的 β=0 专用路径可用预填 NaN 的输出缓冲区检查旧数据是否参与计算。捕获前准备好分块对应的内核对象，保留到图重放结束。在真实权重上分别核对稳态和大批次形状，再按服务里的实际形状派发。 [Qwen4 QKVZ 分块](../../projects/pro6000_qwen3_35b_a3b/reports/gdn-qkvz-bf16-cutile-tiles.json)

分块改变 GEMM 输入形状时，可记录库实际选择的分块、Split-K 数和归约方式。在相同输入上锁定原归约路径，分别比较数值误差与调度收益。用 CUDA Graph 比较多流时，给各流独立暂存区，通过事件接合，并记录整段耗时。 [Qwen4 HC 同归约回放](../../projects/pro6000_qwen3_35b_a3b/reports/hc-prefill-parallel-lt.json)

优化索引状态池时，先比较整条收集、内核和写回路径。覆盖全冷、全热和混合槽，以及原地写回和连续分块。分别记录库在每种入参下实际选择的计算路径。跳过初始状态时，用调度元数据证明状态为空，并在独立审计中与设备掩码和最终状态核对。 [Qwen4 GDN 状态池回放](../../projects/pro6000_qwen3_35b_a3b/reports/gdn-prefill-indexed-pool.json)

涉及 JIT 内核时，可用启动日志核对代表形状、数据类型和算法分派对应的编译是否在正式窗口前完成。若有新特化在测量中触发，保留原计分窗口，并将编译时段与首批、后续请求的延迟对照。 [Qwen4 GDN 首次编译案例](../../projects/pro6000_qwen3_35b_a3b/reports/r38-gdn-prefill-state-after.md)

筛选重复执行的投影时，记录同权重热缓存、驱逐缓存及多层权重轮换三种计时。轮换使用不同层的实际权重，逐层对照输出，保留独立投影和端到端吞吐的各自结果。 [Qwen4 30 层轮换回放](../../projects/pro6000_qwen3_35b_a3b/reports/gdn-qkvz-bf16-layer-cycle.json)

对分页稀疏核的访存候选，记录页表、真实步长和索引顺序。回放可用合成数值复现访问地址，记录哪些数据来自服务及哪些是合成的。若想在相邻查询之间共享 tile，分别统计选择集合的重合和同槽位重合。 [Qwen4 QSA 路由回放](../../projects/pro6000_qwen3_35b_a3b/reports/qsa-cake-sm120-captured-route-locality.json)

改动 CTA 顺序时，检查所有输出 tile 均恰好覆盖一次，并验证无法整除分组的尾部。服务内可在同一批输入上对照原内核，把诊断和正式性能运行分别记录。 [Qwen4 CTA 分组筛选](../../projects/pro6000_qwen3_35b_a3b/reports/qsa-cake-sm120-cta-group-sweep.json)

## 反伪优化检查

复测外部榜单成绩时，固定评分器、硬件、输入和候选产物。逐轮保存同机重测的基线、候选绝对延迟和倍率。控制 GPU 缓存残留时，两侧在计时窗外执行同等操作，记录数据量和 L2 容量。需要判断频率影响时，将只读采样与各个计时窗对齐。 [外部 GPU 算子榜单复现](../../knowledge/methodologies/external-kernel-score-reproduction.md)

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

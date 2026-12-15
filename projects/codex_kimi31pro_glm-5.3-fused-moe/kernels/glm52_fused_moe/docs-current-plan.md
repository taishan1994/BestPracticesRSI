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

当候选将完整 logits 替换为 token ID 时，对照原生验收器核对有效输出、接受长度及拒绝计数。对同一批真实隐藏状态，先用变长草稿和占位值验证边界，再回放服务实际草稿和采样结果。记录温度、logits 处理、输出 logprobs、静态掩码及随机验收等选项对应的派发条件。 [Qwen4 草稿布局回放](../../projects/pro6000_qwen3_35b_a3b/reports/target-greedy-verification-layouts.json)

对筛选上界做低精度暂存时，可以对上界和阈值施加同一单调编码，将编码相等的项一并保留并用原精度重算。核对编码的单调性、列表膨胀、容量回退和最终输出，再用硬件计数比较中间矩阵压缩的流量收益。 [Qwen4 区间暂存回放](../../projects/pro6000_qwen3_35b_a3b/reports/target-int8-fp8-upper-replay.json)

若需要归因 DRAM 写流量，可用相同容量的只读缓冲区驱逐 L2，并独立记录驱逐所用方法。用二进制资源用量排查本地内存分配和溢出。冷缓存下的硬件计数同时对照包含后续消费者的无 profiler 图重放。 [Qwen4 MoE 只读驱逐](../../projects/pro6000_qwen3_35b_a3b/reports/moe-fp8-gate-up-read-eviction-counters.json)

## 反伪优化检查

目标是超过外部榜单时，冻结公开评分版本、公开标杆、每档绝对耗时、本地基线和硬件环境。记录本地倍率、逐形状绝对耗时及榜单原生约束的验证结果；正式排名按同一榜单环境复测。单次 kernel 启动等执行限制用 profiler 核验。 [外部算子榜单复现](../../knowledge/methodologies/external-kernel-score-reproduction.md)

从固定上游版本准备评分文件时，在每轮启动前校验允许使用的题面和评分文件。归档校验结果，并使用显式清单向评分目录复制文件。

候选倍率和绝对延迟方向冲突时，用相同种子、独立初始状态和交错顺序配对复测两个候选。记录各档的绝对结果、状态正确性及其对后续父候选选择的影响，同时保留单轮原始分数。 [Kimi-Linear 配对复测](../../projects/pro6000_KLD/runs/r11/prefix-pair.json)

动态调频硬件上的候选比较须在同一实际频率协议下执行。尝试锁定 SM 和显存时钟并归档锁定值及权限结果；不能锁频时，不能把缺省 boost 当成固定频率。正式前后至少三轮交错配对，分别记录每轮目标 SM/显存时钟、测量中的时钟样本、温度、功率和 clock-event 原因。频率不一致、降频原因改变或影响大于观测收益的轮次标为不确定，增加重复或换到共同可用档位，不据此宣布优化或退化。离散筛选保留原始结果但不得晋级；官方榜单协议另有约定的复测另行记录，不改变本地配对结论。同一组基线与候选的预热和间隔一致，避免热稳定一侧与冷启动 boost 一侧直接比较。

MoE 或路由分派算子须证明全部 token–expert 对及其权重均被消费，shared expert 对每个有效 token 都执行。小 shape 直通只能用于缩小反馈范围；候选晋级前在与计时相同的完整 shape 和分派入口验证，包括尾块以及单专家、空专家和重度倾斜路由（适用时）。按来源分别核对总有效对数、专家边界和未填充行，再让正确性输入覆盖实际计时代码路径。任何不可见异常、空指针、计数滞后或主机预分配元数据不得绕过真实输入、必要权重读取或完整写回检查。 [GLM-5.3 Fused MoE 全路由与全 shape 门禁](../../projects/codex_kimi31pro_GLM-5.3-Fused-MoE/kernels/glm52_fused_moe/contract.md)

若需控制不同计时试次之间的 L2 缓存残留，用两侧相同的计时窗外设备读写和同步，将扫过的字节数与 L2 容量一起记录。以独立协议归档每轮重测的 baseline、候选绝对延迟及倍率汇总，保留原版评分程序和连续解码语义。 [Kimi-Linear 缓存控制](../../projects/pro6000_KLD/runs/final-validation/prepare_cache_control.py)

候选优势随权重准备顺序翻转时，可用同二进制 A/A 测量辨识度，再分别交换准备顺序与每个种子的执行顺序。布局和绑定兼容的串行诊断可以共用权重及暂存，仍重新初始化每次解码的有效状态，并保留正式评分器的独立结果。 [Kimi-Linear 顺序对照](../../projects/pro6000_KLD/runs/r213/a-a-summary.json)

改动预期保持数值时，可逐步对比两版的输出与有效状态张量。对带预留容量的缓存，沿着有效视图比较，记录实际比较的字段。编译资源变动可能改变协作网格，应记录各入口实际准备的线程块数，必要时在共同可用的网格复测。 [Kimi-Linear 路由配对](../../projects/pro6000_KLD/runs/r171/paired.json)

若在既有长度范围内增加了缓存容量回退，从阈值前一步开始连续解码，将阈值两侧的状态和输出纳入对照。固定评分形状仍用来比较延迟。 [Kimi-Linear 两处边界回放](../../projects/pro6000_KLD/runs/r188/paired.json)

单次协作启动使用预热后的固定步数窗口。报告逐 kernel 实际次数，并把临时 GPU 阶段计时与正式计时隔离。 [协作 Decode 的实际启动核验](../../knowledge/methodologies/cooperative-decode-launch-audit.md)

当输入长度决定不同编译入口时，分窗口核对实际发射名称和次数，并用连续解码验证阈值处的输出与全量状态。

驻留目标改变时，比较相同实际网格下的不同二进制，再比较相同二进制的不同实际网格。按窗口验证发射的网格和块尺寸，同时归档静态寄存器和栈资源。 [Kimi-Linear 驻留诊断](../../projects/pro6000_KLD/runs/r224/diagnosis-before.md)

可切换的预打包布局由实际载入的原生二进制声明，加载端按该布局准备权重。归档候选编译模式和源码摘要，并用同一参考权重完整核对输出及状态。 [预打包布局与编译产物](../../knowledge/methodologies/weight-layout-binary-contract.md)

更改临时布局的生产与消费顺序时，检查两端对向量宽度、行步长及分块置换的解释是否一致。加入曾经出错的偏移作为反例，随后执行触发新布局的具体评分形状。 [MLA 成对指针地址核对](../../projects/pro6000_KLD/runs/r198/layout-audit.json)

修改会改变缓存分块或暂存尺寸时，可先在无 GPU 容器检查编译产物声明和加载端分配，覆盖旧缓存复用、扩容和尾块，减少正式跑卡前的返工。

改变 Tensor Core 指令或数据精度时，留存与计时同一二进制的实际指令和寄存器、栈、共享内存。区分静态反汇编和运行时计数。候选采用实验精度时，在质量结果之外核对任务的精度约束。 [Tensor Core 指令与资源核验](../../knowledge/methodologies/tensor-instruction-resource-audit.md)

比较原生二进制的静态操作码时，按计时入口限定反汇编范围，并以产物散列关联到对应运行。报告寄存器与栈两项，便于定位线程分工改动带来的局部存储开销。

权重传输占主导时，用同卡同字节量的连续读、分段读和带网格同步的分段读做对照，记录显卡 SKU，并分别保存逻辑读速、独立对照和整步评测时间。 [权重读流诊断](../../knowledge/methodologies/weight-stream-diagnostic.md)

网格同步路径出现长等待时，在独立插桩构建中保存各线程块到达与放行时刻，分别报告到达差和最后到达到典型放行的时间。改动后的原版评级继续使用无插桩产物。 [线程块到达时间诊断](../../knowledge/methodologies/grid-barrier-arrival-profile.md)

阶段标记编号与执行顺序不一致时，按实际执行顺序计算同一线程块的相邻间隔。存在少量活跃线程块时，把间隔中位数和到达跨度并列审阅。

把工作移到较早阶段时，使用两版共享的起止标记，直接测量覆盖移动前后位置的完整窗口。另保存无插桩的同网格配对结果，确认窗口收益传到整步延迟。 [Kimi-Linear 共享专家对照](../../projects/pro6000_KLD/runs/r172/diagnosis-after.md)

融合删除阶段标记时，保存预期移除的标记并校验其余标记完整。按形状分派不同编译入口时，逐个归档入口静态资源和可核验的实际发射。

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

## 当前工程执行计划（GPU5 基线绑定阶段）

1. 完成原始 `check.py` + 四个真实 expert 权重 shape × seeds × numeric stress，并核对入口不静默改为合法更小的 T。任何进度脚本均不改 reference/checker 逻辑。
2. 使用原 `benchmark.py` 六档测时。保存 gate stdout，clean baseline source+build hashes 和实际 SM/memory 采样；未锁频不代表同频晋级数据；如未达到0.1440继续诊断而非停止目标。
3. 以已验证路由和所有输入真实计算为前提，优先做真正的 BF16 grouped GEMM（cuBLASLt grouped matrix layout / 合适 CUTLASS C++）；其上 gate/activation/down 和FP32 归约仍全部实际进行。不得使用任何同事模型的解法或 trace。
4. 每个新候选都小规模多 expert 数学测试→全部公开 T 数值筛选→原始检查与计时。失败的旧 `grouped_moe`/`CUTLASS` 接头留在 runs 作为未通过诊断，不集成到考核入口。
5. 用一轮合格证据更新 observability、图表组与 RSI 改进引用，再让实际分数决定后续候选。显式计数小T路由相关性、尾部加载、每个 expert 必须消费等约束。

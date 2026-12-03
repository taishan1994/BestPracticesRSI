# vLLM / SGLang issue、PR 与官方博客调研

信息截止：2026-12-03（Asia/Shanghai）。服务于本项目 Kimi-K3.1-Pro / 两台 B300、AgentX C20 的实验准备，GB300 资料保留其硬件身份。延续[国际调研](../2026-12-03-international/REPORT.md)，本轮仅做外部研究与静态补丁审读，未修改部署镜像、运行远程实验或启用任何新参数。

补充：[SGLang forward 热替换与 Together Compiler](../2026-12-03-hot-reload/REPORT.md) 单独记录此前遗漏的 #53817、其 Draft/plugin-first 状态及常驻引擎方法。原有 23 个条目和 7 篇博客的证据快照不变。

## 1. 最值得优先参考的内容

1. **先核实已合并的正确性修复。** vLLM `#70553` 修复直接涉及 K3.1 的 native AttnRes race；它不是一个可用“吞吐换正确性”取舍的优化项。还需检查 SGLang PD 的 abort、传输完成与内存回收版本链。
2. **优先观察实际重算，而不是只看缓存命中。** MooncakeStore 中有 attention KV，不代表存在可恢复的 KDA checkpoint；草稿滑窗与物理大块也可能压低可用前缀。`#71288`、`#67547` 是重点候选，尚未合并。
3. **严格 PD 需要检查 NIXL backoff。** 已合并的 `#71368` 将 Mamba checkpoint backoff 改为 opt-in；旧行为可能把一段 prefill 留到 D。conditional PD 与 strict PD 的需求不同。
4. **容量提升和服务加速分开验收。** `#66503` 在 B300 上报告 2.93× token 容量，同时短热前缀测试并无吞吐提升；不能把容量倍率直接写成加速倍率。
5. **融合算子需检查实际 batch shape 与拓扑。** `#69998` 已合并，但有默认路径和另需显式打开的路径；公开成绩是 GB300，不是本项目 B300 C20 的预测。

上述编号均链接到下文一手来源；实验顺序为本项目建议。`Merged` 只说明进入相应上游分支，**不证明本项目现有镜像已包含，也不证明某个 release 已回移**。

## 2. vLLM：筛选结果与采用边界

状态来自本轮网页审读；合并日期不是首次发布日期。完整快照 hash、状态锚点与主张见本目录 CSV。

| issue / PR | 截止状态 | 可参考内容 | 对本项目的处理 |
|---|---|---|---|
| [#71268](https://github.com/vllm-project/vllm/issues/71268) | Open | MooncakeStore 并发上升时吞吐下降、TTFT 飙升与命中下降 | 32 H100、TP8/PP4 聚合；只迁移诊断方法 |
| [#71288](https://github.com/vllm-project/vllm/pull/71288) | Open | 将“可恢复前缀”与“应重算并建立 checkpoint 的目标边界”分开 | 多轮 KDA 恢复实验优先候选 |
| [#66503](https://github.com/vllm-project/vllm/pull/66503)（关联 [issue #66451](https://github.com/vllm-project/vllm/issues/66451)） | Open | DCP 下按 replicated draft page 调整 packed groups，减少内部浪费 | B300 直接相关；先容量与布局一致性，再测服务 |
| [#67547](https://github.com/vllm-project/vllm/pull/67547) | Open | 显式 prefix-match-unit 下滑窗/草稿组细粒度命中 | K3.1 多轮/DSpark 候选，需验证边界与草稿窗口 |
| [#70647](https://github.com/vllm-project/vllm/pull/70647) | Closed，未合并 | 类似细粒度命中的另一实现，作者关闭以支持 #67547 | 读它的实验与讨论，不叠加两个实现 |
| [#71368](https://github.com/vllm-project/vllm/pull/71368) | Merged，12-02 | Mamba checkpoint backoff 默认 false，显式选择 conditional PD 行为 | 核查 P/D 配置、实际 remote tokens 与 D prefill |
| [#70553](https://github.com/vllm-project/vllm/pull/70553) | Merged，11-30 | native AttnRes 缺失 barrier 导致 shared-memory race | 冻结可信镜像前优先核查 |
| [#69998](https://github.com/vllm-project/vllm/pull/69998) | Merged，12-02 | TP8/DCP8、DCP16 specialized decode，wide steps 与 hybrid EP 调度 | 确认内核条件；分开默认变更与 opt-in 项 |
| [#71123](https://github.com/vllm-project/vllm/pull/71123) | Open | non-DCP DEP P → DCP D 的 NIXL pull 配对 | 目前是拓扑能力候选，作者明确不声称 AgentX 加速 |
| [#69369](https://github.com/vllm-project/vllm/pull/69369) | Open | NIXL push 放开 PP/SSM 与同 DCP 尺度配对限制 | push/pull 是不同契约，不能仅去掉启动检查 |
| [#70650](https://github.com/vllm-project/vllm/pull/70650) | Draft | rank-local component offset/stride/length，旧 payload key 版本隔离 | 有 CPU 字节回归；真实 GPU/Store 性能仍待验证 |
| [#70188](https://github.com/vllm-project/vllm/pull/70188) | Merged，11-27 | B300 AgentX PD 的 c64/c264/c640 配方 | 沿用上一轮版本分析；worker 数不能直接照搬 C20 |

### 2.1 KDA 缺失 checkpoint：命中与恢复是两件事

`#71288` 针对 GPU 前缀逐出后仍有 attention 数据、却缺失 KDA checkpoint 的情况，让回放建立后续可复用的状态，而不是把“存在 KV”误报为可恢复命中。作者的 H100 特定负载在 C16/C32 报告收益，但每点仅一次，C2 还有吞吐下降；并非 B300 PD 已验证收益。[PR #71288](https://github.com/vllm-project/vllm/pull/71288)

静态审读其下载补丁，变更将 `checkpoint_targets` 经 lookup/IPC 传递到已有建点路径，含重试相关回归；生产修改集中在 connector，新增 scheduler 测试不等于修改 scheduler 实现。建议记录 `restorable prefix`、checkpoint 目标、实际 replay tokens 和下一轮命中，确认是“本轮重算一次、以后可复用”，不是错误跳过计算。补丁身份与文件列表见 [patch-audit.json](patch-audit.json)。

### 2.2 大物理块、草稿窗口与细粒度命中

`#67547` 的讨论提供 GB300 DEP16 1P1D、AgentX C32 的作者测量，并讨论了 prompt-tail、短于原 writer 的请求和 connector 部分填充等边界。两位作者对部分测试差异给出不同设计解释，不能概括成某方已证明另一方错误。`#70647` 已让位给它；当前应围绕主候选复现，不同时堆叠两个补丁。[#67547](https://github.com/vllm-project/vllm/pull/67547)、[#70647](https://github.com/vllm-project/vllm/pull/70647)

本项目应测试相同 prefix 的短/长分支、取消后重试、Store restore 和拒绝后草稿状态；把 target 输出正确性、草稿 AL、recomputed tokens、TTFT、ITL 分开统计。`--prefix-match-unit 128` 是来源测试条件，须先检查实际版本、物理块和 connector 是否支持。

### 2.3 Packed planner：2.93× 容量没有变成 2.93× 吞吐

`#66503` 的镜像 backport A/B 固定 8 B300、可用 KV 内存与运行条件，报告 token 容量 2,383,127 → 6,978,296；同一热前缀短 burst 的 total TPM 中位数反而下降 1.46%。这证明“减少浪费”的机会，尚不能证明缓存压力下的长期收益。CPU 合入基线验证、镜像 backport 和 NIXL PD 验证是三种身份，后者未完成。[PR #66503](https://github.com/vllm-project/vllm/pull/66503)

静态补丁审读确认涉及 packed planner 与测试，未改变外部 Store 协议。若单独应用于 P 或 D，仍需重新核对 block geometry、stride 与交接，不能因协议未变就推定两侧布局兼容。

### 2.4 Strict PD 的 D 端残余 prefill

`#71368` 解释了 checkpoint cut 如何把 `[C,N)` 留到 D 做 prefill，影响 decode-only 内核/CUDA Graph 与 DP 均衡。新配置为 `kv_connector_extra_config.mamba_checkpoint_backoff`，默认 false；依赖 checkpoint hit 的 conditional PD 则需要显式 true。Push 的兼容 hash 还会检查该设置。先看来源版本与真实路由，再确定测试值。[PR #71368](https://github.com/vllm-project/vllm/pull/71368)

`#71123` 虽新增异构配对，在同卡预算 GB300 AgentX 的一组对照里，DEP P 的用户生成速度更高，却有更差的 TTFT/E2E；作者解释为请求在 P 等待、D batch 更小。不能只看 decode tok/s/user 来判断拓扑胜出。[PR #71123](https://github.com/vllm-project/vllm/pull/71123)

### 2.5 先核查 AttnRes，再评估 specialized decode

`#70553` 的 race 影响 K3.1 部分层的 prefill 与 decode。作者区分了早期 barrier 实验、review 后代码与 racecheck 证据；因此应核对最终合并修复或等效 backport，不能仅看是否曾运行 GSM8K。[PR #70553](https://github.com/vllm-project/vllm/pull/70553)

`#69998` 含默认更新，也含默认关闭的 `VLLM_KIMI_K3_LOW_LATENCY_DECODE` 与 `VLLM_KIMI_K3_HYBRID_EP_MOE`。它的 width 是 verify token rows，不能把 C20 直接解释成 20 rows；投机长度和实际运行请求数会改变 shape。先确认已有 specialized path，再逐项对照，保留标准路径回退。[PR #69998](https://github.com/vllm-project/vllm/pull/69998)

## 3. SGLang：直接候选、能力前提与排除项

| issue / PR | 截止状态 | 可参考内容 | 适用边界 / 结论 |
|---|---|---|---|
| [#40045](https://github.com/sgl-project/sglang/pull/40045) | Merged，09-20 | Kimi K3 的 PP P + DCP D + DSpark，含 draft head slicing | 历史能力前提；K3.1 仍以对应 cookbook 与当前源码为准 |
| [#53167](https://github.com/sgl-project/sglang/pull/53167) | Open | ShardQ：prefill 按 query rows 而非 heads 分工 | 有 B300 unit 与其他硬件实测；不是 B300 全服务加速证明 |
| [#54672](https://github.com/sgl-project/sglang/pull/54672) | Draft | DCP top-k merge 直接写 local KV slots，省后续 localization | H20 算子结果；B300 DCP8 与端到端未测 |
| [#50956](https://github.com/sgl-project/sglang/pull/50956) | Draft | host Mamba-state pool 与 KV pool 独立调比例 | K3.1 数据来自 VR200，收益接近重复噪声，不能直接推荐数值 |
| [#50958](https://github.com/sgl-project/sglang/pull/50958) | Open | PP stage forward 结束后提前发送最后 KV chunk | 当前排除 MLA 与 transferred recurrent/DSA state；**不推荐应用于本项目 Kimi** |
| [#39500](https://github.com/sgl-project/sglang/pull/39500) | Merged，09-16 | 可选 PD KV checksum | 需结合 #39729 的兼容与一致性修复，开关不是无条件生效 |
| [#39729](https://github.com/sgl-project/sglang/pull/39729) | Merged，10-25 | mismatch 决策跨 rank 一致、layout signature、verify-once | 某些不同 TP/PP、D radix cache 组合会跳过校验；必须检查日志 |
| [#54097](https://github.com/sgl-project/sglang/pull/54097) | Open | router 重发现优先读取 live `/model_info` PD role | 只有动态 role switch/重注册场景相关，非固定 1P1D 吞吐开关 |
| [#54535](https://github.com/sgl-project/sglang/pull/54535) | Closed，未合并 | Full DWDP、prefetch、fabric gather 探索 | 保留通信/显存预算思路，不当作上游已支持配方 |
| [#54730](https://github.com/sgl-project/sglang/pull/54730) | Closed，未合并 | EP × DWDP、tray 内 MegaMoE 与 NVLS，依赖 #54535 | 两个探索 PR 不代表两份可累加收益；GB300 tray 假设不能套到 B300 |
| [issue #34815](https://github.com/sgl-project/sglang/issues/34815) | Closed，因 inactivity 自动关闭 | 两台 B300、K3 PP8 P + DCP8 D 的低负载 TTFT floor | **关闭不代表修复**；可借鉴 idle PP/ring/consensus 排查 |

### 3.1 ShardQ 与 top-k：检查收益究竟在哪一段

`#53167` 将大 prefill 的 query row 分片，并用对称内存 exchange 减少重复读。它明确有 row 阈值、group 一致性和负载均衡条件：小 shape 的 exchange 可能得不偿失。B300 单元测试与早期 VR 实测/质量结果来自不同 revision，不能并成一份 B300 端到端证据。[PR #53167](https://github.com/sgl-project/sglang/pull/53167)

`#54672` 把 local slot/count 输出并入 top-k merge；其 H20 DCP4 微基准覆盖多 shape，仍明确未测 B300 DCP8 与完整 Kimi 服务。若 profiler 显示 localization 只占很小比例，应按总时延占比估算上限，再决定是否投入适配。[PR #54672](https://github.com/sgl-project/sglang/pull/54672)

### 3.2 缓存配额：state slots 可以先于 token bytes 用尽

`#50956` 允许在 host 总字节预算内重新分配 KV/state 比例，或者对 ratio 路径单独调整 state。作者对 VR200 K3.1 的小幅改善同时报告用户速度下降和测量噪声；应根据 state thrash / KV thrash 的实际证据双向扫描，不能固定“state 越大越好”。最新审读版本补了 pool sizing 测试，没有新增 GPU 性能验证。[PR #50956](https://github.com/sgl-project/sglang/pull/50956)

### 3.3 异步交接：校验必须生效，释放必须等完成

`#39500` 提供 checksum，`#39729` 处理单 rank mismatch 导致批次分歧、retraction 二次校验和布局不匹配等问题。后者明确跳过部分拓扑/D radix 组合，所以“命令里写了 flag”不是“该请求已校验”。验收阶段记录生效范围及 mismatch；性能测试固定是否开启，单列额外成本。[#39500](https://github.com/sgl-project/sglang/pull/39500)、[#39729](https://github.com/sgl-project/sglang/pull/39729)

LMSYS 的缓存生命周期文章还解释了 abort 后 RDMA 写仍可能在途，不能立即复用目的槽位。针对本项目应补取消、超时、拒绝、peer 失联、slot 快速复用与多 rank 一致性回归；不因为正常请求压测通过就略过这些路径。具体版本链按文中列出的 release、deferred release 和 ack 修复检查，不孤立移植一个 PR。[官方文章](https://www.lmsys.org/blog/2026-10-26-cf-security/)

## 4. LMSYS 与 vLLM 官方博客：机制、代码与可迁移性

| 官方文章 | 最值得读的机制 | 与 issue / PR 的关系及限制 |
|---|---|---|
| [vLLM K3.1 Day-0，11-04](https://vllm.ai/blog/2026-11-04-kimi-k31-pro) | packed MLA/indexer/KDA、token-sharded prefill、精确 top-k、fused DSA | 对应 #66503 的 allocator、#69998 的后续 decode 演进；博客不证明所有后续改动已进旧镜像 |
| [vLLM Hyper Optimizing K3，10-16](https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel) | 小矩阵 shape 分档、通信融合、共享专家 overlap、L2 预取；隔离优化与标准回退 | **K3 不是 K3.1**；840+ tok/s 是 synthetic AL=6 的 decode 场景；AgentX 的 1.8×还跨 16/8 GPU |
| [LMSYS Unified Radix Cache，08-11](https://www.lmsys.org/blog/2026-08-11-unified-radix-cache/) | FULL 路径、MAMBA checkpoint 分别验证，同一个前缀身份不等于同一个复用边界 | Kimi 状态管理的原理入口；session-aware 与实现同时改变，不是单因素收益；Rust prototype 非当前所有功能 |
| [LMSYS HiCache distributed serving，11-02](https://www.lmsys.org/blog/2026-11-02-hicache-distributed-serving/) | CP page ownership、PP consensus、draft restore、D 本地命中只收缺失 suffix | 与 #50956、#40045、#34815 的问题域相连；unified L3 需 integration build，hybrid/draft 仍列后续 |
| [LMSYS H200 PD 优化，11-05](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/) | 先确认 P 供给不足，再拆 Indexer、通信和 MoE；按实验分支记账 | DeepSeek-V4.1/H200 的 BF16 Indexer 路径不同于 Blackwell；三次 run 的 SD 不是请求 p99 |
| [LMSYS request isolation，10-26](https://www.lmsys.org/blog/2026-10-26-cf-security/) | admission、abort notification、deferred free、ack、checksum 的完整生命周期 | #39500/#39729 只是其中一环；Kimi 项目迁移回归方法，不继承特定模型事故范围 |
| [SGLang K3.1 Day-0，11-04](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support) | MegaKernels、DFlash2、按并发分档的聚合/PD/宽 EP | 补充 SGLang 官方新站；GB300 路径与 B300 要分开，DFlash2 与正式 DSpark 不混用 |

本轮深入阅读 7 篇官方文章；既有 [H20 方法论](../../../../knowledge/methodologies/sglang-antgroup-h20-deepseek.md)保留，未重复归档其全文。

### 4.1 对两台 B300 / C20 最有用的博客方法

- **P 队列与 D 空闲先对齐时间轴。** H200 文章展示了从 P 供给定位到 indexer 的过程；迁移的是“排队→forward→模块”的归因顺序，而不是其 Tile/BCG 参数或性能倍率。
- **区分节省计算与节省网络。** P 的 cache hit 省 prefill，D 的本地 prefix reuse 才可能省交接；两者命中边界还必须与 KDA、draft 一致。HiCache 文章中的 GLM/B300 full-KV 演示并不自动验证 Kimi/DCP 状态组合。
- **保留会话活跃信息。** Unified Radix 的 session 引用影响逐出顺序，并非把内存永久 pin 住；应用提供稳定 session 身份前，先检查 AgentX 客户端是否携带、如何关闭和复用。
- **把 optimized path 的进入/退出条件当作结果的一部分。** 记录 shape、内核、fallback 次数和 CPU 调度空洞。换了参数而实际仍走标准路径，不能据此判断该优化无效。

这些是基于上表文章与 PR 的实验推论，尚无本地效果结论。

## 5. 接入当前四组实验的建议

项目任务卡为：双单机副本、加 long-prefill-token-threshold、跨两机单实例、1P1D；AgentX C20，固定 seed。先保留四组基线身份，再给选中的 1P1D 做以下单项对照。研究任务没有执行远程部署；实验仍先经过[硬件验收](../../../../skills/gpu-hardware-acceptance/SKILL.md)。

| 优先级 / ID | 对照 | 观测与判定 |
|---|---|---|
| P0 / U01 | 冻结基线版本，核对 #70553 与 SGLang PD 生命周期修复是否存在 | 用镜像源码/等效 backport、native extension build 证明包含；不以发布时间代替 ancestry |
| P0 / U02 | 1P1D strict PD 的 checkpoint backoff 与默认行为核查 | P remote token count、D prefill tokens、checkpoint stride、ITL；conditional PD 单独记身份 |
| P0 / U03 | 不改参数，先统计 KDA/DSpark 重算与状态命中 | GPU/Store hit、可恢复边界、计算 tokens、AL、P/D queue；先确认 #71288/#67547 的触发条件 |
| P1 / U04 | 可信基线 vs #71288 独立实验镜像 | C20 固定 seed/trace；短长分支、冷/热/逐出重载；TTFT/TPOT/ITL 和输出质量一起看 |
| P1 / U05 | 基线 vs #67547；不要叠加 #70647 | 短于旧 writer 的请求、草稿窗口、部分 connector load；同时报告缓存接近满时的退化 |
| P1 / U06 | 基线 vs packed planner #66503 | 固定可用 KV bytes；先核对 P/D 布局，再制造真实会话容量压力；报告容量与输出吞吐两张表 |
| P1 / U07 | 当前 specialized decode vs #69998 支持的 opt-in 路径 | 核查 D worker 内 NVLink/multicast；跨两台 B300 的 TP16 不继承 GB300 单 NVLink 域假设；记录 verify rows、kernel/fallback；一次只开一个候选 |
| P2 / U08 | SGLang ShardQ / top-k / host state ratio | 仅在对应 hotspot 或 thrash 存在时投入；#50958、closed DWDP 不进入当前默认配方 |

`long-prefill-token-threshold` 仍是任务卡中的独立变量。不要把“只加该阈值”与更换调度策略、chunk budget、partial-prefill 数量一起改动；是否改变调度必须由实际镜像的 CLI、源码和日志确认，而不是借另一个 scheduler PR 的收益解释结果。

每次升级/补丁先通过短功能与状态回归，再按同 seed 与同一轨迹重复测量；报告 C20 同预算输出 goodput、TTFT/TPOT/ITL 分位数、错误/取消、P/D 阶段分解、实际缓存与重算。若原镜像不能提供完整源码身份，标为“包含状态未知”，不直接替换正在对照的基线。

## 6. 取证、状态与仍存在的缺口

- 检索按 repo + K3.1/Kimi/PD/cache/DSpark 等词展开，审读关联讨论、关闭原因和测试范围；不是穷尽两个仓库全部历史。GitHub search 返回数随时间变化，也不是已逐条审读数。
- GitHub REST 在部分 search 后触发匿名限流，后续改读公开 PR 页面及补丁；失败请求保留在 trace。PR 状态取网页主标题附近的状态，**不取“被引用 PR”的状态，也不把 closed issue 的 completed 标签当修复证据**。
- 本轮选取 23 个 issue/PR 页面与 7 篇官方博客。`status.csv` 记录页面状态、可核对的合并日期/commit 与未知项；`sources.csv` / `documents.csv` / `evidence.csv` / `claims.csv` 按既有 DeepResearchRSI 契约留档。短摘录用于定位，不是网页全文备份。
- 下载并静态审读 #71288、#66503、#54097 的补丁，hash、下载所含 commit 与文件列表存入 `patch-audit.json`。动态 PR 页与 patch 可能在抓取间变化；补丁身份以其 hash/commit 为准，网页 benchmark revision 不自动等于下载补丁。
- 尚未核对现用镜像是否包含上述 merged PR，未编译/运行补丁或独立重算作者逐请求原始日志。源码审读、CPU 回归、GPU 算子测试、完整质量评估和 AgentX 稳态性能是不同证据等级。

停止原因：已完成候选、排除项、博客机制与本项目实验映射；镜像包含关系、目标机触发条件和实际收益仍待复现阶段验证。

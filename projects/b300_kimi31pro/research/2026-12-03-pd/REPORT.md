# B300 / GB300 部署 Kimi-K3.1-Pro 的 PD 分离调研

信息截止 2026-12-03。目标模型按 `moonshotai/Kimi-K3.1-Pro` 识别。本轮使用 DeepResearchRSI 上游 `e23a8ef7b855be82208de587e4c0c3eef5a51d89` 的任务骨架与证据校验器，人工编排检索、源码核对和综合。硬件验收引用尚未提供，本轮交付外部资料与实验设计，部署阶段需先通过 [硬件门禁](../../../../skills/gpu-hardware-acceptance/SKILL.md)。

## 1. 调研结论

优先研究两条路线。**vLLM + Dynamo + NIXL + Mooncake Store** 的 B300 配方有明确镜像、版本、并行和外部测试入口，适合与 [KSEO 单机聚合基线](../../references/kseo-single-node-baseline.md) 衔接。**SGLang + Mooncake + DFlash** 有 B300 1P1D 的阶段测量与质量结果，适合作为另一运行时的候选。GB300 的大规模 PD、WideEP 和混合并行单独记录，迁移前核查互联。[c-b300-layout] [c-sglang-b300]

当前资料能支持选择候选和制定复现实验。尚未获得可按本项目统一 SLA、真实采样、相同请求和资源预算重算的跨方案逐请求原始数据。因此，当前最优方案与相对单机提升幅度仍需本地比较。

## 2. 来源与判定方法

优先级为官方配方源码、官方 cookbook、原始测试仓库和模型/草稿卡。区分「源码明确配置」「维护者报告的测量」「本地已验证」与「本项目推断」。本轮没有本地 GPU 测量。

机器可读资料见 [来源](sources.csv)、[证据](evidence.csv)、[原子主张](claims.csv)、[文档索引](documents.csv) 和 [运行记录](run.json)。`documents/` 保存用于核验的短摘录，索引记录快照 hash，来源备注另外记录所读取完整文件的 hash。逐字摘录用于引用核对，不能替代原始实验复现。

## 3. B300 的 vLLM / Dynamo 路线

### 3.1 布局和资源

一个 P 或 D worker 使用一台 8 卡 B300。P 为 TP8 + DCP8，路由专家 EP8 / MegaMoE；D 为 TP8 + DCP8，以低延迟 decode 路径执行。当前配方列出下表。表中并发属于外部 AgentX 测试点，不直接等于本项目业务负载。[c-b300-layout] [c-b300-points] [官方配方源码](https://github.com/vllm-project/vllm/blob/main/recipes/models/moonshotai/Kimi-K3.1-Pro.yaml)

| 客户端并发 | P:D worker | B300 台数 / GPU | 草稿 tokens | D 的 max-num-seqs |
| ---: | --- | --- | ---: | ---: |
| 1 | 1P1D | 2 / 16 | 7 | 64 |
| 20、48 | 1P3D | 4 / 32 | 5 | 64 |
| 64 | 1P2D | 3 / 24 | 4 | 64 |
| 264 | 2P3D | 5 / 40 | 5 | 128 |
| 640 | 4P5D | 9 / 72 | 5 | 128 |

P/D 比例随负载选择。以上是可追溯参考点，台数为按每 worker 一台推导。若仅有两台，先验证 1P1D，再根据阶段压力设计新比例。

### 3.2 固定版本与真实采样

参考镜像为 `vllm/vllm-openai:kimi-k31-mc-f4c9618@sha256:01257a77db1a749f97a542431d40c89cbec750c2f1585282e5975b4872ea7b19`，vLLM 身份为 `0.1.dev25380+gf4c96184b`，Dynamo 为 `ec06c09e7232e24f6faeec4069acdc61e4379916`，Mooncake 为 0.3.14。正式 DSpark 草稿 revision 为 `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f`。[c-runtime] [c-draft]

源 recipe 的真实解码使用 block rejection；公开吞吐测试另有 synthetic acceptance 配置。草稿 token 数、接受长度与实际解码质量分别记录，性能复现和真实业务测试各建身份。[c-sampling] [草稿卡](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)

KSEO 单机候选使用另一 Dynamo 镜像组合，并明确 standard rejection。进行 PD 对比时先统一采样、草稿、镜像与业务能力，或增加成对消融。当前 AgentX 配方含 `language-model-only`，图文交付候选需要调整并重新验收。

### 3.3 两条 KV 路径及配置补全

NIXL 承担 P→D 状态交接，Mooncake Store 承担共享 host DRAM KV，配方通过 MultiConnector 组合两者。B300 原始环境为 AWS EFA，NIXL 使用 LIBFABRIC。状态包含 KDA，必须核对 P/D 的 SSM layout、KV dtype、分片和 block 兼容。[c-kv-path]

本次实际抓取的 c64/c264 渲染 JSON 均只展开一个 P 与一个 D，Frontend 为 round-robin，Mooncake 显示通用容量默认值。配方 runbook 明确要求按表扩展 worker，并另补服务和路由设置。因此 JSON 需要与 runbook、原始 YAML 合并审阅后形成可执行清单。[c-renderer-gap]

在本地 RoCE/IB 环境中，先测真实设备缓冲区传输及 NUMA/NIC 映射，替换 EFA 专属设置并生成新候选。保留 P/D 交接失败、Store 命中/未命中、重算和容量回收证据。

## 4. 版本分歧及更新记录

| 配方身份 | 观察到的变化 | 研究处理 |
| --- | --- | --- |
| 11 月早期 B300 参考 | 旧镜像及包含 660 的并发组 | 保留 KSEO 既有历史身份 |
| vLLM PR #70188 / InferenceX `747bde06` | 调整为 1/20/48/64/264/640；维护者关联一次通过的 sweep | 作为已有测试说明的固定候选 |
| InferenceX `f3385fd7925be8f28e9d82eca06e4d504f2be437` | 12 月删除未公开开关及部分旧环境设置 | 保留为近期修改，性能需重新确认 |

vLLM PR #70188 已合并，其作者报告固定版本 sweep 六个性能点、五次 GSM8K 测试通过。此次读取的 InferenceX PR #5175 页面为 Closed，首帖仍说明近期 sweep 的 TTFT 待更新。将两个源码版本和测试状态并列，证据不足以推定删开关后的版本具有相同性能。[c-version-drift] [c-measured-sweep] [c-later-gap] [配方 PR](https://github.com/vllm-project/vllm/pull/70188) · [原始测试 PR](https://github.com/SemiAnalysisAI/InferenceX/pull/5175)

部署前核对最终 env/argv 与所选源 commit。若为了支持当前硬件、图文或采样修改配置，另记变更和结果。

## 5. SGLang 的 B300 路线

官方 cookbook 提供 B300 两台八卡 1P1D 的验证记录，使用高吞吐 P 和 Balanced D。列出三项阶段结果如下。[c-sglang-b300]

| 原文条件 | 官方文档记录 | 可比较范围 |
| --- | --- | --- |
| P，90% prefix hit，C32，P90 TTFT ≤15s | 362,093 tok/s | 高缓存命中场景的 P 阶段数据 |
| D，8K context，batch64 | 2,583 tok/s，P90 TPOT 26.07ms，AL2.77 | 指定上下文及 batch 的 D 阶段 |
| D，8K context，C1 | TPOT 4.89ms，AL2.96；无投机 9.6ms | 单请求投机对照 |

文档列出 AIME26×8 的质量结果为 1.000，并说明尚无完整 cookbook speed sweep。上述表格维持原文阶段口径，端到端有效吞吐及长上下文容量要另外验证。[SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro)

其 P 高吞吐策略为 PP4×PCP2，D Balanced 为 TP8×DCP8×EP2。文档要求 DCP 的 PD 传输使用 Mooncake，DFLASH 两侧相关配置一致，D 重启后同步重启 P 以刷新映射。[c-sglang-handoff]

复现前从 cookbook 生成并保存当前 P/D 命令，记录实际代码 commit、镜像 digest 和 draft revision。图形化页面中的可选组合，按各自 Verified 状态核对。

## 6. GB300 配方与可迁移内容

### 6.1 vLLM / Dynamo

近期 GB300 TP8+DCP8 配方为 1P5D、48 GPU，在 C44/C104 使用不同草稿长度和分块设置。每个 worker 由两个 4-GPU tray 组成，保留 MNNVL 组网身份。另有混合 DP×TP / EP32 的高并发 D，以及较早的 DEP16 配方。DEP16 为每侧 TP1×DP16×EP16、合计 32 GPU，使用旧镜像与 preview draft，按独立版本复现。[c-gb300-layout] [c-gb300-dep] [GB300 原始来源](https://github.com/SemiAnalysisAI/InferenceX/pull/5109)

B300 每 worker 单机八卡，GB300 每 worker 可跨 tray；两者主机内存、MNNVL、RDMA 和亲和关系需分别核查。单机 B300 的节点数不能直接替换 GB300 tray 数。

### 6.2 SGLang / Dynamo

SGLang 官方 GB300 AgentX 方案按会话量改变形态，包括中等并发 1P2D，以及高并发 2P1D/3P1D 加 WideEP16 D。博客明确记录测量中 DFlash 接受长度；cookbook 进一步说明部分 AgentX 数据使用固定接受长度，以及图像构建包含未合并改动。性能参考须保留这些条件。[c-gb300-sglang]

可迁移的是按并发选择 D 形态、分离阶段、缓存与放置的实验思路。面向本机的真实 DFlash 接受率、低并发时延和长上下文质量需要补测。[SGLang Day0 博客](https://www.sglang.io/blog/kimi-k3.1-pro-day0-support)

## 7. 优化技巧转换为本地实验

以下为本项目根据来源提出的待验证实验。搜索顺序按实测瓶颈调整。

| 优先级 | 假设与候选 | 对照和判定 |
| --- | --- | --- |
| P0 | KV 格式与 KDA 状态一致，交接能减少 D 重算 | 单请求及多轮工具样本核对输出、Transferred/Loaded KV、重算、取消与恢复 |
| P1 | P/D 容量不均造成排队 | 同资源聚合组 vs 1P1D/1P2D 等候选，扫描到达率与阶段队列 |
| P1 | DCP 释放 MLA/indexer KV 容量，但带来通信成本 | 固定资源和请求，比较可执行 DCP 档，测容量、Decode 耗时与通信 |
| P1 | KDA state slots、图捕获或 MoE workspace 先耗尽显存 | 同时扫描 max-num-seqs、KV 预算与 graph sizes，监控峰值及 OOM |
| P2 | Prefill 阻塞短的后续轮次 | 比较长 Prefill 分块阈值与 token 预算，检查 TTFT 尾部 |
| P2 | Prefill 路由专家负载不均 | 比较 EPLB 开关、迁移周期，记录每 rank token/计算及迁移开销 |
| P2 | indexer 开销受分块、logits dtype 和 top-k 实现影响 | 分别试 BF16 logits、DeepSelect、logits workspace 预算，逐项质量回归 |
| P2 | 共享池反复驱逐或 miss 造成重算 | 比较容量、水位、预取与尾页策略，核对命中收益及 CPU/RDMA 开销 |
| P2 | 草稿长度与并发不匹配 | 真采样下扫 DSpark/DFlash 参数，测实际 AL、验证成本、输出质量及 TPOT |
| P3 | 会话亲和与负载均衡存在取舍 | 保持数据相同，对照 KV-aware、least-loaded 与亲和策略，记录实际 worker 选择 |

参数线索包括 RecoverSSM、低延迟 Decode、按验证行数设置 graph capture，以及 P/D 分别选择 GEMM/通信实现。对本机支持且正确的路径逐项消融，再确认组合收益。[c-optimization]

稀疏 Attention KV 和 KDA 状态共同构成缓存需求。预算需覆盖活跃请求、草稿状态、图与 workspace、P/D 传输中的双份资源。SGLang cookbook 还记录对称内存、MegaMoE workspace 和 KDA slots 的限制，按具体版本复核。[c-sglang-memory]

## 8. 给复现阶段的交接建议

1. **先冻结比较任务。** 实际节点数、网络、硬件验收、主模型 revision、SLA、数据与预算缺失时补齐，再部署。
2. **建立同资源聚合组。** 使用既有单机方案得到实测基线，再根据 PD 实际资源数测多聚合副本整体。两组保持采样、缓存、质量和入口计时可比。
3. **vLLM 先试最小 1P1D。** 固定某一个有来源的版本，核验控制面、P/D 状态与 Store，之后试业务所需比例。
4. **SGLang 1P1D 作第二路线。** 先复现可核查的阶段条件，再接同一端到端任务。框架差异作为配置因素记录。
5. **真实业务和性能参考各记账。** 原始 AgentX、固定 shape 冷/热缓存和真实多轮轨迹分别测试。真实解码候选按本项目门禁晋升。

## 9. 未解决问题

- 未获得 B300/GB300 当前所有点的公开逐请求原始数据，不能重算统一 SLA 或不确定性。
- 近期去除镜像专用开关后的 B300 配方尚缺已核对的性能 sweep，保留版本分歧。
- 本机 RoCE/CX8 环境与 AWS EFA 之间的性能、内存注册和 connector 兼容待验收。
- 模型、草稿和镜像的完整本地身份，以及图文、工具、长上下文和取消恢复仍需正式冻结。
- 当前没有证据证明外部某一 PD 配比在本项目的 100000/768、C261/351 负载下优于同资源聚合。

本轮停止原因为外部资料已足以交接候选，同时上述证据与目标机缺口仍存在。下一轮围绕所选配方补齐条件后进入 ReproduceRSI。

增量阅读：[国际扩展调研](../2026-12-03-international/REPORT.md) 补充 TRT-LLM、llm-d、FlashStates、kern、海外服务商反例与 E00–E10 实验清单；本报告原有版本和证据身份保留。

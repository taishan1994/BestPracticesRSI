# Kimi-K3.1-Pro：B300 / GB300 国际部署与优化扩展调研

信息截止：2026-12-03（Asia/Shanghai）。这是[上一轮 PD 调研](../2026-12-03-pd/REPORT.md)的增量，保留 KSEO 单机聚合部署作为对照。本文的性能均为外部作者报告；尚未在本项目目标机复现。

后续补充：[上游 issue/PR 与官方博客分析](../2026-12-03-upstream/REPORT.md)，专门核对修复状态、配置排除条件及两台 B300/C20 的验证顺序。

## 1. 结论与选择顺序

除了已有的 vLLM/Dynamo、SGLang 配方，本轮新增 TensorRT-LLM、llm-d、FlashStates、kern Decode 插件以及海外服务商的工程经验。现有证据支持按瓶颈选择方案，不能据此评选跨平台的统一冠军。

建议 B300 先沿用上一轮已固定版本的官方配方，依次验证：**同预算聚合与 PD → 缓存复用与路由 → P/D 容量配比 → 投机与融合算子**。有 GB300 NVL72 资源时，再增加 TRT-LLM 和宽 EP/DP 对照。FlashStates、kern 应作为独立实验分支，质量与状态一致性通过后再讨论收益。这是本项目的实验建议，不是来源已证明的最优顺序。

## 2. 路线覆盖与证据强弱

| 路线 | 实际硬件 / 资源身份 | 本轮读到的证据 | 如何使用 |
|---|---|---|---|
| vLLM + Dynamo / SGLang | B300、GB300，见上一轮 | 官方配置、阶段性能、版本差异 | 当前 B300 主路线 |
| TensorRT-LLM | GB300 NVL72；聚合 8/16 GPU，PD 32 GPU | 官方部署与质量验证矩阵 | 增加第三引擎候选，未发现同口径胜出数据 |
| llm-d + vLLM | GB300 40 GPU，3P1D | 社区维护的 K8s 配方，成绩待公布 | 缓存感知路由、NIXL + Mooncake 的编排参考 |
| NVIDIA Dynamo 官方 dev 配方 | GB300 聚合 8 GPU / 2P1D 24 GPU | AgentX 表格，GB300 不启用投机 | 增加性能反例与官方 K8s 入口 |
| FlashStates | GB300 8 GPU，**聚合** | 同底座对照、公开汇总 JSON、单次测量 | 多轮混合状态缓存优化候选 |
| kern + SGLang | GB300，P8 + D8 GPU | 可执行 Decode 插件说明、小规模质量与合成多轮结果 | 隔离替换 D 的计算后端 |
| OpenRelay + SGLang | MI355X 单节点 / 双节点 PD | 运营方实测、NIC 故障定位、负收益案例 | 迁移网络诊断与投机选择方法 |
| AMD ATOM / ROCm vLLM | MI355X | 厂商算子机制、质量与测试条件 | 迁移思路，CUDA 平台需要对应实现 |
| Fireworks K3 rollout | GB300；**Kimi K3，非 K3.1** | 服务商解释状态一致性与调度 | 间接证据，不继承模型或吞吐成绩 |
| BLACKBOX 对 Fireworks 的比较 | 单机 8 B300 | 一方发布的业务成绩，含缓存输入 | 保留线索，不当作开源 PD 配方 |

对应来源见下文 [S01–S12]。检索覆盖模型名变体、prefill/decode、disaggregation、cache、GB300/B300，以及 NVIDIA、vLLM、SGLang、llm-d、AMD、Fireworks、Together、Baseten、Modal 等生态。没有找到符合本轮证据要求的部署资料，不等于该机构没有相关能力。未把二手转载、社交帖峰值或其他模型的成绩纳入排名。

## 3. 新增部署方案

### 3.1 TensorRT-LLM：32 GPU 的异构 P/D 并行布局

官方验证矩阵为聚合 TEP8、聚合 DEP16，以及 **2 个 TEP8 Context + 1 个 DEP16 Generation，共 32 GPU**；PD 的三组服务须在同一 NVLink 域。DEP8 每 rank 约 270 GiB 权重，文档指出无法容纳；DEP16 约 184 GiB。配方使用 FP8 KV、DFlash2，PD 使用 Python/NIXL transceiver，并传递草稿上下文 DCX。它是完整的第三引擎路线，但不是 B300 的直接命令替换。[S01：TRT-LLM 部署指南](https://nvidia.github.io/TensorRT-LLM/latest/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.html)

复用 KDA 状态需显式开启 block reuse，并配置 prompt frontier / 分支快照。DFlash2 的 block verification 与 xgrammar 有兼容限制；工具调用、强制 JSON、图像、长上下文应分别验收。不要把其他引擎的 PP 布局或 DSpark 草稿参数移植过来。[S01](https://nvidia.github.io/TensorRT-LLM/latest/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.html)

### 3.2 llm-d：缓存感知的 3P1D 服务池

文档给出 GB300 40 GPU：3 个 TP8/EP8 P，加一个 DP16/EP16 D；NIXL 负责交接，MooncakeStore 提供缓存共享。EPP 接入 tokenizer/render 和 ZMQ 缓存事件，按精确前缀选择温热 P，再平衡 D。该路径标为 community，未被 nightly E2E 覆盖，性能表仍待发布。[S02：llm-d 模型指南](https://llm-d.ai/docs/dev/well-lit-paths/models/kimi-k3-1)

这里值得迁移的是调度信息链：**模板与 token 一致 → hash/block 配置一致 → 缓存事件可靠 → 再做缓存收益与队列负载权衡**。不能仅看到 `always-disagg-pd-decider` 就推断它优于聚合。文档的多轮 benchmark 只模拟工具等待，没有真实 `tools` 数组，应另补工具调用质量测试。这是配置审读与本项目的验证建议。[S02](https://llm-d.ai/docs/dev/well-lit-paths/models/kimi-k3-1)

### 3.3 官方 Dynamo：保留一个重要反例

同页 GB300 AgentX 报告如下，两种拓扑均关闭投机：

| 拓扑 | GPU | 并发 | 输出 tok/s/GPU | 用户输出速度 p50（tok/s） | TTFT p50（ms） |
|---|---:|---:|---:|---:|---:|
| 聚合 TP8 | 8 | 32 | 39.89 | 76.7 | 428 |
| PD，2P1D，每 worker TP8 | 24 | 48 | 23.08 | 87.1 | 656 |

这是不同预算、不同并发的来源观测，**不能计算成公平的 PD 加速比**。它提示本项目必须同时画用户延迟和每卡效率曲线，不能预设拆开以后所有指标都会提高。该 dev 页面另有多模态/pre-release 项，不能与此表混合。[S03：Dynamo 官方配方](https://docs.dynamo.nvidia.com/dynamo/dev/recipes/kimi-k3-1-pro)

## 4. 最有价值的新增优化技巧

### 4.1 FlashStates：把完整可恢复状态作为缓存单元

FlashStates 不只保留 MLA token 页，还保留恰好对应会话末端的 recurrent state；结合块内状态导出、按省下的 prefill 成本逐出、会话叶节点保护及 Mooncake recovery-unit 管理，减少下轮从旧块边界重算。相关功能由其 vLLM / Mooncake 分支提供，不能当作上游通用开关。[S04：实现变更](https://github.com/FutureMLS-Lab/FlashStates/blob/main/docs/what-flashstate-changes.md)

GB300 对照为同底座的 8 GPU 聚合 TP8/DCP8、DSpark 5、640 GiB Mooncake；固定 1,050 个 2,048-token GPU 块。每点新引擎，预热后回放一小时，读取第 15–45 分钟；每点仅一次，不能声称统计显著或 PD 收益。[S05：测量说明](https://github.com/FutureMLS-Lab/FlashStates/blob/main/benchmarks/README.md)

本轮下载公开汇总 JSON 并复算 C52：

| 指标 | 官方 vLLM | FlashStates |
|---|---:|---:|
| 输出 tokens/min/GPU | 6,377 | 8,683 |
| 换算输出 tok/s/GPU | 106.28 | 144.72 |
| TTFT p90（秒） | 9.13 | 1.95 |
| cache hit rate | 0.908 | 0.968 |
| uncached tokens p50 | 2,677 | 896 |

吞吐比为 `8683 / 6377 = 1.3616`。同时 C24 的 TTFT p90 为 0.91 → 0.97 秒，并非每点每项均改善。这里只复算作者汇总值，未独立重放逐请求日志。计算入口为 [recompute_metrics.py](recompute_metrics.py)，输入与 SHA256 见其旁文件。[S06：原始汇总数据](https://raw.githubusercontent.com/FutureMLS-Lab/FlashStates/main/docs/figures/k31-sweep.json)

### 4.2 vLLM 原生优化：先确认当前版本是否已经包含

上游解释了三条可直接核对的机制：按 token 切分 prefill，避免各 rank 重复 indexer；DCP top-k 先传少量候选，检测溢出后回退完整候选以保持精确；将 MLA、indexer、KDA 状态打包，减少交接碎片。GB300 的 340K 单请求 TTFT 为 15.89 → 9.42 秒；这是一项指定条件对照，不是所有业务 1.69×。[S07：vLLM 技术文章](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

工程推论：先用版本、日志和 profiler 确认这些路径是否生效；已经包含时避免重复改造。DCP 增加容量也增加通信，需将低并发短上下文和高并发长上下文分别测试。KV/索引量化会改变精度身份，单独记录质量回归，不能只测能容纳多少会话。[S07](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

### 4.3 kern：只替换 SGLang Decode 的模型计算

该项目有 GB300 P8+D8 的插件入口：P、router、scheduler、缓存池、传输、采样由 SGLang 提供，D 使用 kern forward。作者在 64 个合成多轮会话的一组对照中报告输出 2,083 → 2,300 tok/s、平均 TPOT 23.3 → 20.5 ms，并报告两次完整 GSM8K；不等于生产稳定性证明。[S08：部署与结果](https://github.com/pegainfer-project/kern-k31/blob/main/docs/try-in-sglang.md)

约束包括 GB300 sm103a、指定镜像、page64、BF16 KDA state、TP8/DCP8 和最多 256 sequences。P/D 的状态布局必须相同。建议只在独立实验中替换 D，固定 P 和负载；重点补长序列、拒绝后状态、工具调用、多模态和重启恢复。文档中对 GB300 RDMA 的泛化表述不作为本项目硬件结论，实际传输能力需按具体云平台及驱动验收。[S08](https://github.com/pegainfer-project/kern-k31/blob/main/docs/try-in-sglang.md)

### 4.4 OpenRelay：逐 rank 检查 NIC 可达性，投机也有负收益

运营方在 MI355X 双节点 PD 中遇到 Mooncake 配错 NIC：每条 rail 只能到对端同编号 NIC，显式 rank→NIC 映射后交接成功。可迁移的是逐 rail 可达性、GPU/NIC 亲和与交接校验方法；`ionic_*` 设备名不能复制到 B300。[S09：OpenRelay 原文](https://openrelay.inc/blog/kimi-k3-1-pro-mi355x)

该文也报告长 uncached prompt 高负载下，DFlash 不能突破 P 吞吐瓶颈；拆分降低 token 延迟但占用更多资源。文中“两台聚合约 780 tok/s”是估算，作者明确未同时测两台。应比较实际完成请求和 SLO goodput，避免用估算当实测对照。[S09](https://openrelay.inc/blog/kimi-k3-1-pro-mi355x)

### 4.5 AMD：迁移融合与通信思路，保留测试身份

ATOM 的工程点包括融合 indexer 投影、共享专家与路由专家并行、DCP，以及小批量的低延迟融合路径。其 mono decode 的 5.78 → 3.84 ms 来自 MI355X、C1、8K/1K、固定 synthetic AL 3.84，不能用作 B300 真实接受率的预测。ROCm vLLM 也单列量化与标准接受路径的质量结果。[S10：AMD 技术文章](https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-1-pro-on-amd-instinct-gpus.html)

对本项目的启发是先看 Nsight 中算子启动、HBM 读、indexer/top-k 与通信各占多少，再决定融合/量化优先级；不能直接照搬 HIP/AITER 参数，或把算子微基准倍率写成服务吞吐倍率。

### 4.6 Fireworks：多轮状态一致性与有界 prefill 等待

Fireworks 的文章针对 **Kimi K3 的 RL rollout**。可借鉴 MLA/KDA 在同一前缀恢复、ReplaySSM 只提交已接受 token，以及共享 EP 组的 attention DP 组在短等待窗口内合并 prefill。其已测系统使用 inline prefill，同时解释了 PD 的交接成本；没有证明 K3.1/B300 的 PD 优势。[S11：Fireworks 原文](https://fireworks.ai/research/kimi-k3-on-fireworks-fast-rl-at-frontier-scale)

迁移为实验时应限制等待上限，并同时看 padding、EP 空转、TTFT 尾部与 decode 干扰；接受长度提升也不能直接等同端到端吞吐提升。

### 4.7 BLACKBOX / Fireworks：业务性能线索的使用边界

BLACKBOX 发布单机 8 B300 的对比，包含最高 20.23M total TPM；计数包括缓存输入，3.6× 是不同并发下各自峰值之比。它是发布方的一手比较陈述，不是 Fireworks 双方共同审计，也不是公开的 PD 源码配方。当前无法从中恢复完整引擎参数与统一逐请求测量，因此保留为“缓存与并发容量拐点”的调查线索，不列入可复现 PD 排名。[S12：BLACKBOX 原文](https://www.blackbox.ai/blog/kimi-k3-1-pro-fireworks-capacity)

## 5. 本项目实验清单

以下均是待验证假设。开始前执行[硬件验收](../../../../skills/gpu-hardware-acceptance/SKILL.md)，通过后冻结模型/草稿 revision、镜像 digest、驱动、拓扑、数据和客户端版本。

| ID / 优先级 | 实验与控制变量 | 必须记录 | 通过条件 / 回退 |
|---|---|---|---|
| E00 / P0 | 同总 GPU 预算：多个聚合副本 vs PD；同时保留 KSEO 单机参照 | GPU/CPU/NIC 资源、TTFT/TPOT p50/p90/p99、输出 tok/s/GPU、SLO goodput | 质量和错误率先合格；任一关键指标退化如实保留 |
| E01 / P0 | 冷缓存、热前缀、多轮真实输出续接、分支会话四种负载 | cached/uncached tokens、recompute、KDA 占用、cache miss、各阶段时延 | 相同 token 历史可恢复；不能用历史录制输出替代本次真实输出来“制造命中” |
| E02 / P0 | 显式 rank/NIC 映射与默认映射；不改变计算配置 | rail 连接矩阵、实际传输路径、交接 bytes/time、重传、超时 | 大状态交接后生成正确；没有目标平台证据不修改系统网络参数 |
| E03 / P1 | least-loaded / cache-aware 路由；固定总预算 | 每个 P 的命中/队列、D rank 负载、路由额外时延、事件丢失 | 命中收益大于等待及路由开销；事件陈旧时有回退 |
| E04 / P1 | 固定总卡数扫描 P:D 和每 worker 并发 | P queue、D idle、HBM/KDA state、有效输出与拒绝请求 | 用 SLO goodput 选比例，不按外部拓扑机械复制 |
| E05 / P1 | 投机关/开，draft 长度分档；固定真实采样参数 | AL 定义、拒绝率、verify rows、draft 时间、P/D 利用率 | 真正减少每个输出 token 的总成本；P 瓶颈时允许关闭 |
| E06 / P1 | 当前 vLLM 已有 token-sharded / DCP / fused path 对照 | 实际 kernel、context/batch、通信、workspace 与缓存容量 | 不把已启用优化重复计入增益；量化另跑质量 |
| E07 / P2 | FlashStates 同底座聚合对照，再探索 PD | frontier/recovery-unit、逐项消融、完整 state 的缓存/迁移 | 状态正确后至少三次独立重复；聚合成绩不直接归给 PD |
| E08 / P2 | GB300 上固定 P，只替换 kern D | manifest/hash、状态 dtype/layout、长上下文与工具质量 | 每项功能通过；记录 BF16 state 与基线差异 |
| E09 / P2 | GB300 TRT-LLM 聚合与 2P1D；另做跨引擎对照 | 32 GPU 身份、DCX、FP8KV、DFlash2、grammar 功能 | 区分功能不等价的配置；不与 8 卡结果直接比倍率 |
| E10 / P2 | 有界 DP prefill pairing，仅在实现支持时 | 等待上限、padding、EP 利用率、decode jitter | 改善总有效吞吐且不破 TTFT SLO；不支持则保持候选状态 |

SLO goodput 的本项目口径：满足约定 TTFT、TPOT、成功状态及质量条件的请求所产生的输出 tokens / 完整测量时长；另报 requests/s。分母不能删除错误请求、超时、ramp-up 或 drain 而不说明。业务轨迹保留工具等待和会话寿命；纯算力压测另开结果身份。

```mermaid
flowchart LR
  H[硬件验收与版本冻结] --> B[同预算聚合 / PD 基线]
  B --> P{瓶颈定位}
  P -->|P 排队 / 重算| C[完整状态缓存与温热路由]
  P -->|D 步延迟| D[投机 / 融合 / Decode 插件]
  P -->|交接 / 通信| N[NIC 映射 / 打包 / 拓扑]
  P -->|容量 / 负载偏斜| R[P:D 配比 / DCP / DP-EP]
  C --> V[质量 + 长上下文 + 故障恢复 + 重复测量]
  D --> V
  N --> V
  R --> V
  V --> A[归档正负结果与可复现配置]
```

## 6. 证据归档与未解决问题

本轮沿用 DeepResearchRSI `e23a8ef7b855be82208de587e4c0c3eef5a51d89` 的任务骨架和验证器，人工检索与审读；未声称运行了不存在的全自动研究服务。`sources.csv → documents.csv → evidence.csv → claims.csv` 记录短摘录、原始下载 SHA256 和来源边界；`run.json` 记录检索范围与缺口；`validation.json` 记录结构校验。动态 dev/main 来源的 hash 固定的是本轮下载，部署前仍需重新固定源码 revision、镜像和依赖。

本轮没有目标机硬件验收、GPU 运行日志，也没有所有路线的统一逐请求原始记录。FlashStates 仅独立复算了公开汇总；kern、服务商成绩仍为作者自报。GB300 NVLink 域、x86 B300 RoCE/EFA、MI355X 的拓扑与内核不能互换。TRT-LLM / llm-d 可作为部署候选，尚无证据说明在本项目负载下优于既有配方。

另审读了 [B300 社区故障记录](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/discussions/18)，包含 NVLS multicast、JIT 依赖和 reset 后容器句柄问题。因本轮完整下载失败，仅作为诊断线索，不加入已归档主张；其中 GPU reset / Docker restart 会影响运行任务，本轮未执行，也不写成所有 B300 的默认步骤。

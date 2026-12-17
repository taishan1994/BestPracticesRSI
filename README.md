# BestPracticesRSI: A Self-Improving Framework for Evidence-Driven LLM Inference Optimization

![BestPracticesRSI 整体框架图，包含硬件验收、项目优化、知识复用和 RSI 框架进化](assets/framework-paperbanana.png)

## 项目简介

BestPracticesRSI 是一套面向大模型推理部署和算子优化的实验工作流。先验收目标硬件，再调研外部配方、建立本地基线，根据实测瓶颈逐轮优化。每轮保留候选改动、测试口径和原始证据，最终交付可复现的配方和适用边界。

项目经验会归档并在后续实验中复用。项目也可以推动框架自身进化，提出流程、技能或评估器改进，经过回放和回归验证后形成新版本。

[完整框架](framework.md) · [测试基准 B1–B4](benchmarks/README.md) · [知识库](knowledge/) · [更新记录](docs/updates/)

[英文论文 PDF](paper/BestPracticesRSI.pdf) · [LaTeX 源码与图表复现](paper/README.md)

[FlashStates B200 实验归档](projects/flashstates-b200/README.md) · 标准与论文式 AgentX 回放、真实 Agent、NVLink PD 与非 PD 双卡对照。

## Dashboard

[KernelBench CUDA 三项实验与复现步骤](benchmarks/kernelbench-cuda/README.md) · GLM Fused MoE、DeepSeek NSA、MegaQwen Decode。启动本地服务后，从项目筛选器选择任一算子即可切换三张结果卡。

![Dashboard 四宫格，展示迭代优化、测试基准、经验沉淀和框架演进](assets/dashboard-four-panel.png)

| 页面 | 可以查看什么 |
| --- | --- |
| 迭代优化 | 按项目查看 Prefill、Decode 和其他测量轨迹，点击测点查看本轮改动、结果和证据。 |
| 测试基准 | 查看 B1–B4 的负载、并发、SLA 与运行说明。 |
| 经验沉淀 | 按证据类别浏览经验和方法论，点击使用次数追查项目、轮次与实际用法。 |
| 框架演进 | 查看哪一个项目推动了流程、工具或评估规则的修改，以及如何验证。 |
| 硬件报告 | 查看设备规格、算力、带宽、通信实测及官标对比。 |

[打开在线 Dashboard](https://taishan1994.github.io/BestPracticesRSI/) · [数据填写指南](dashboard/DATA_GUIDE.md) · [使用说明](dashboard/README.md)

本地可用 Python 3.10+ 在仓库根目录启动实时看板，或导出离线页面。

```bash
python -m dashboard serve --host 127.0.0.1 --port 8765
# 或生成独立 HTML
python -m dashboard export --output dashboard/artifacts/dashboard.html
```

## 已运行的实验

| 实验与口径 | 基线 | 优化后 | 提升 | 证据 |
| --- | --- | --- | --- | --- |
| DeepSeek‑V4.1‑Flash，四卡 TP4，固定 8K 服务吞吐 | Prefill 18,692.26 输入 tok/s（C4），Decode 689.49 输出 tok/s（C22） | 原非融合确认版 24,892.34（C6）和 901.94（C29） | Prefill **+33.17%**，Decode **+30.81%** | [结项报告](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/README.md#服务吞吐结果) |
| Qwen4‑35B‑A3B，RTX PRO 6000 SE 单卡，固定 8K 达标点 | 原始 R0，Prefill 32,732.04 输入 tok/s（C2），Decode 1,652.26 输出 tok/s（C47） | R41，36,244.36（C8）和 2,461.68（C73） | Prefill **+10.73%**，Decode **+48.99%**。同并发关缓存对照为 **+1.98%**、**+4.43%** | [结项报告](projects/pro6000_qwen3_35b_a3b/reports/closeout-20261210.md) |
| FA4 PR #3109，单卡，固定频率下 285 个算子场景 | 冻结原版 1.00× | R15 Prefill **1.0406×**，Decode **1.2100×**，两阶段等权 **1.1221×** | 总体 **+12.21%**，数值验收通过，性能目标为 1.20× | [验收归档](projects/FA4/archive/2026-12-10-pr3109-weaveprofiler/README.md) |
| Kimi‑K3.1‑Pro，四机 AgentX 文本回放，均值 SLA | 四个独立 TP8，最高达标并发 C237，最高达标输出 131.90 tok/s/GPU（C236） | Dynamo 2P2D，C373，234.94 tok/s/GPU | 并发 **+57.4%**，每卡最高达标输出 **+78.1%** | [四机配方对照](projects/b300_kimi31pro/reports/four-node-pd-comparison.md) |
| Kimi‑Linear Decode，单卡 KernelBench，L2 控制五轮复测 | R184 配对的 PyTorch，2K / 8K / 16K 平均 11.924 / 11.901 / 11.930 ms/步 | R184 同窗口 0.316 / 0.375 / 0.400 ms/步 | 评分器平均配对倍率 **32.8955×** | [五轮复测](projects/pro6000_KLD/runs/final-validation/README.md) |

固定长度服务实验、AgentX 配方对照和算子微基准各有自己的分母。DeepSeek 与 Qwen4 的全程结果比较各自的达标测点，并发随配方变化。Kimi 四机实验的投机验证设置随配方变化。Kimi‑Linear 的评分倍率随同轮 PyTorch 基线波动，归档同时提供绝对时延。

## 在 Harness 中使用

1. 在 `projects/<项目路径>/` 放置 `AGENTS.md`。写明模型版本、硬件资源、目标与 SLA、测试基准、已知基线、产物目录和停止条件。现成例子见 [Qwen4 AGENTS.md](projects/pro6000_qwen3_35b_a3b/AGENTS.md) 和 [FA4 AGENTS.md](projects/FA4/AGENTS.md)。
2. 在 Codex、Claude Code 或其他 harness 中打开本仓库，把目标项目的 `AGENTS.md` 路径写进任务提示。若 harness 可以配置工作目录，可将目标项目设为工作目录，并保留对仓库根目录文件的访问。
3. 按项目指令执行硬件验收与测试。每轮保留原始记录和证据，再更新 Dashboard 数据、知识使用记录和阶段结论。

可直接使用这样的任务提示。

```text
请先读取 projects/<项目路径>/AGENTS.md 和 framework.md，按项目要求执行。
使用基准 2，分别搜索 Prefill 和 Decode 的最大达标并发。
先完成硬件验收，再核对已有基线。每轮记录实际改动、指标、门禁判定与证据。
若应用了知识库条目，在 knowledge_uses 中写明实际用法。项目结束时归档配方与复现材料。
```

[完整提示词模板](template.md) · [新项目任务卡](OptimizationRSI/README.md)

## 样例：DeepSeek‑V4.1‑Flash 四卡优化

四张 RTX PRO 6000 Blackwell Server Edition 96 GB，TP4。两条轨迹分别对应 `8192→1` 的 Prefill 场景和 `8192→1024` 的 Decode 场景。每个并发点使用 10×并发的正式请求数，前者以平均 TTFT ≤ 2 s 筛选，后者以平均 TPOT ≤ 30 ms 筛选。

![DeepSeek‑V4.1‑Flash 的 Prefill 与 Decode 优化轨迹](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/throughput-iterations.svg)

R40–41 是原非融合配方的独立确认与干净重建。随后更高的个别筛选点保留其未晋级判定。完整实验参数、历史增幅分母及后续选定的融合配方见归档。

### Prefill 每轮改动（8192 输入，1 输出）

| 轮次 | 改动 | 具体说明 | 吞吐 tok/s | 历史增幅 | 状态 |
| --- | --- | --- | --- | --- | --- |
| Baseline回测 | 原始配方 | 使用原始配方：序列容量32、token预算4096、DSpark最大投机深度7；作为最终累计收益的正式分母。 | 18,692.26 | — | 正式基准 |
| 1 | 启用 PCIe AllReduce | 启用针对PCIe互联的跨卡AllReduce路径，让TP4推理中的跨卡求和使用该实现，目标是降低通信开销；保留相同模型与精度配置。 | 20,082.12 | 7.44% | 单轮筛选观测 |
| 2 | NUMA/加载路径调整 | 将CPU执行与内存分配绑定到GPU4–7所在的NUMA1，并调整到可运行的权重加载路径，尝试减少跨NUMA访问；加载路径变化本身不能解释为稳态推理加速。 | 20,096.92 | 0.07% | 波动量级，未确认 |
| 5 | DSpark 投机深度7→3 | 每轮最多草拟的token数从7降到3，减少未被接受的草拟计算及验证开销；可能牺牲单轮接受长度，需由实际吞吐判断，主要针对decode。 | 20,119.94 | 0.11% | 单轮筛选观测 |
| 7 | BF16 TwoShot AllReduce | 对适用的BF16消息启用TwoShot两阶段聚合路径，采用分片归约与结果分发；配置6MB消息阈值、row_elems=1024，目标是降低相应跨卡求和开销。 | 20,151.60 | 0.16% | 单轮筛选观测 |
| 8 | 8192-token单请求prefill图分支 | 将token预算4096增至8192，并增加单请求8192-token prefill的CUDA图分支，尝试减少长输入拆分、重复调度和CPU发射开销。 | 20,530.68 | 1.88% | 单轮筛选观测 |
| 9 | i8_a2a 8-bit PCIe传输配置 | 将适用的大消息量化为INT8后，以all-to-all组织跨卡传输和归约，减少通信载荷；引入量化误差，不是将模型权重改为INT8。 | 21,320.78 | 3.85% | 单轮筛选观测 |
| 10 | i8_ring 环形传输配置 | 在INT8压缩传输基础上改用Ring：数据按环形拓扑逐步传递、归约和分发，改变各GPU之间的通信顺序与组织方式。 | 22,766.15 | 6.78% | 单轮筛选观测 |
| 11 | 组合DSpark3、TwoShot与i8_ring | 把分别筛选过的DSpark3、BF16 TwoShot及大消息INT8 Ring组合到同一配方中，由消息类型和阈值选择相应通信路径，观察组合效果。 | 22,808.94 | 0.19% | 单轮筛选观测 |
| 12 | 序列容量32→64；图上限128→256 | 服务内部序列容量32增至64，CUDA图捕获上限128增至256，以容纳更多并发序列和投机验证行数；容量上限不等于实际并发或请求总数。 | 22,827.40 | 0.08% | 波动量级，未确认 |
| 14 | 尝试cohort分组调度 | 加入fill/drain分组调度：先集中完成一组可接纳请求的prefill，再推进该组decode，尝试减少两类工作的交替干扰；该分支未确认收益。 | 22,828.53 | 0.00% | 波动量级，未确认 |
| 15 | cohort稳定性修正 | 修正cohort的请求阶段判断，按已处理prompt进度及异步在途状态识别prefill/decode，避免使用滞后的阶段标记；属于调度正确性修正。 | 22,829.19 | 0.00% | 波动量级，未确认 |
| 17 | 增量算子autotuning | 开启有时间预算的算子autotuning，随调参提交合并选择结果，并导出1371条选择记录；未完成成功的独立冻结选择GPU重建，没有晋级。 | 22,837.71 | 0.04% | 波动量级，未确认 |
| 30 | 并发搜索细化 | 在独立服务实例上重测auto调度，细搜邻近整数并发，并按mean SLA选择最高合格点；属于并发/调度参数搜索，没有新增计算kernel。 | 22,839.37 | 0.01% | 波动量级，未确认 |
| 32 | 恢复固定prefill份额0.4并细搜 | 把prefill_compute_share恢复为固定0.4，再细搜相邻并发，比较固定份额与auto对prefill/decode资源分配的影响；不是限制请求数。 | 22,857.82 | 0.08% | 波动量级，未确认 |
| 34 | MHC投影tile、两级流水与K分片调优 | MHC投影tile由32×8×256改为64×24×64，流水1级改2级，K分片1改4，提高投影并行度；保留FP32权重高低TF32语义。 | 23,826.29 | 4.24% | 单轮筛选观测 |
| 38 | MoE shared-memory carveout调优 | 调整目标MoE kernel的shared-memory carveout偏好，使统一L1/shared空间更多分配给共享内存，配合其资源需求；100%是分区偏好，不是SM占用率。 | 24,713.18 | 3.72% | 单轮筛选观测 |
| 39 | MoE按shape调整网格/寄存器预算；MHC post_pre P8 | 主MoE按容量选择launch网格和寄存器预算：8192容量用phase1/2网格4/4，56/64用3/2，其余保留默认；MHC post_pre56/64默认P4→P8，Sinkhorn20次及精度不变。 | 24,891.68 | 0.72% | 单轮筛选观测 |
| 40–41确认 | 三对独立部署确认＋清洁重建，无新增优化 | 进行三对全新独立部署、质量和mean SLA检查，再用新runtime与空可执行缓存清洁重建，确认收益可复现；没有新增性能优化。 | 24,892.34 | — | 已完整确认并发布 |
| 42 | N64权重布局与大prefill计算域 | 为MoE中间维度576的N64尾块重排量化权重和scale，并为大prefill采用M64计算域；改变存储与计算组织，不改变逻辑权重值。输入收益通过配对确认，输出未通过联合晋级。 | 25,895.48 | 4.03% | 3次部署几何均值，未联合晋级 |
| 43/45 | 自适应容量选择＋FC2 M32 | 按实际有效token数匹配执行容量，避免小批次误用大计算域；在大prefill路径中保留FC1的M64组织，将FC2计算tile改为M32，权衡padding与执行效率。 | 26,035.14 | 0.54% | 3次输入复验平均，未联合晋级 |
| 46–49 | FC1紧凑A布局＋投影分段B调度 | FC1使用紧凑共享内存A布局并调整XOR映射；B计算按gate、up分别处理N片段，只解码当前片段，保持每个累加器K顺序，减少共享加载冲突和等待。 | 26,142.61 | 0.34% | 输入配对增益已确认；整配方未晋级 |

### Decode 每轮改动（8192 输入，1024 输出）

| 轮次 | 改动 | 具体说明 | 吞吐 tok/s | 历史增幅 | 状态 |
| --- | --- | --- | --- | --- | --- |
| Baseline回测 | 原始配方 | 原始配方为内部序列容量32、token预算4096、DSpark最大投机深度7，作为8192输入/1024输出场景的正式比较基准。 | 689.49 | — | 正式基准 |
| 1 | 启用 PCIe AllReduce | 启用针对PCIe互联的跨卡AllReduce路径，让TP4推理中的跨卡求和使用该实现，目标是降低通信开销；保留相同模型与精度配置。 | 717.52 | 4.06% | 单轮筛选观测 |
| 2 | NUMA/加载路径调整 | 将CPU执行与内存分配绑定到GPU4–7所在的NUMA1，并调整到可运行的权重加载路径，尝试减少跨NUMA访问；加载路径变化本身不能解释为稳态推理加速。 | 721.82 | 0.60% | 单轮筛选观测 |
| 5 | DSpark 投机深度7→3 | 每轮最多草拟token数由7降到3，减少未被接受的草拟计算及验证开销；同时可能减少每轮接受token数，实测选择吞吐更好的折中。 | 766.28 | 6.16% | 单轮筛选观测 |
| 7 | BF16 TwoShot AllReduce | 对适用的BF16消息启用TwoShot两阶段聚合路径，采用分片归约与结果分发；配置6MB消息阈值、row_elems=1024，目标是降低相应跨卡求和开销。 | 805.80 | 5.16% | 单轮筛选观测 |
| 11 | 组合DSpark3、TwoShot与i8_ring | 把分别筛选过的DSpark3、BF16 TwoShot及大消息INT8 Ring组合到同一配方中，由消息类型和阈值选择相应通信路径，观察组合效果。 | 865.09 | 7.36% | 单轮筛选观测 |
| 13 | prefill_compute_share 0.4→auto（同实例） | 将固定prefill计算份额0.4改为auto，让调度器自动决定prefill/decode的资源分配。876.60来自同一服务实例筛选，后续独立auto轮未复现，不能当最终发布收益。 | 876.60 | 1.33% | 单轮筛选观测 |
| 36 | 自适应验证cost 1.0→1.25 | 将自适应验证策略中的增量验证成本权重1.0调为1.25，改变草拟候选的验证取舍；没有改变模型权重、计算精度或采样/接受判定规则。该轮小幅变化未证明独立统计收益。 | 878.35 | 0.20% | 单轮筛选观测 |
| 38 | MoE shared-memory carveout调优 | 调整目标MoE kernel的shared-memory carveout偏好，使统一L1/shared空间更多分配给共享内存，配合其资源需求；100%是分区偏好，不是SM占用率。 | 891.28 | 1.47% | 单轮筛选观测 |
| 39 | MoE按shape调整网格/寄存器预算；MHC post_pre P8 | 主MoE按容量选择launch网格和寄存器预算：56/64容量的FC1/FC2用3/2，8192容量用4/4；MHC post_pre56/64默认分组P4→P8，Sinkhorn20次及精度保持。 | 901.29 | 1.12% | 单轮筛选观测 |
| 40–41确认 | 三对独立部署确认＋清洁重建，无新增优化 | 进行三对全新独立部署、质量和mean SLA检查，再用新runtime与空可执行缓存清洁重建，确认收益可复现；没有新增性能优化。 | 901.94 | — | 已完整确认并发布 |
| 42 | N64权重布局与大prefill计算域 | 为MoE的N64尾块重排量化权重和scale，并给大prefill采用M64计算域。8192→1024输出吞吐包含前置prefill及投机验证过程，因此该类改动也可能影响端到端指标；输出配对收益区间跨零，未联合晋级。 | 908.88 | 0.77% | 3次部署几何均值，未联合晋级 |
| 43 | 自适应容量选择＋FC2 M32 | 根据有效token数选择执行容量，避免小批次误用大计算域；大prefill路径保留FC1的M64组织，将FC2计算tile改为M32，权衡padding与执行效率。919.80是单轮服务观察，尚未独立确认。 | 919.80 | 1.20% | 单轮筛选，未晋级 |

[完整优化历史与证据索引](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/optimization-history.md) · [结项报告与融合配方结果](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/README.md) · [部署配方](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/deployment.md)

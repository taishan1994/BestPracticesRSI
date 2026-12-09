# KDA：以任务契约和证据组织算子优化

状态：外部方法论与本仓库适配设计，2026-12-08。未安装或运行上游工具，未在本项目GPU上验证收益。

## 来源与名称

这里的 KDA 是 **Kernel Design Agents**，不是 Kimi Delta Attention。原始来源：

- [NVlabs/kda](https://github.com/NVlabs/kda)：通用工作流、依赖与使用范围。
- [Agent Flow](https://github.com/NVlabs/kda/blob/main/docs/agent-flow.md)：任务契约、规划、实现、验证与晋升。
- [Basic Flow Prompt](https://github.com/NVlabs/kda/blob/main/prompts/basic-flow.md)：先阅读本地实现、明确基线与验证路径，再形成可执行计划。
- [KDA² 官方实践，2026-09-27](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)：KDAgent优化KDAttn，数值与计时漏洞、渐进式实现及验证加固。

本轮读取主仓库main的公开文档及上述博客；未固定main的提交SHA，复现前须重新锁定版本。博客对应 [260927-kda-for-kda 发布分支](https://github.com/NVlabs/kda/tree/260927-kda-for-kda)，不能将它与主分支当前能力混为一谈。

## 原始方法的要点

KDA把可复用工作流与具体任务工作区分开。任务先明确目标、输入输出、正确性、实现约束、验证/评估命令及晋升条件；Agent检查本地代码，写计划草案并转成可执行步骤，再逐个实现和验证候选。代码、测量、父候选和失败原因保存在任务工作区。[Agent Flow](https://github.com/NVlabs/kda/blob/main/docs/agent-flow.md)、[Basic Flow Prompt](https://github.com/NVlabs/kda/blob/main/prompts/basic-flow.md)

KDA²展示了从简单shape逐步扩展的实验，也揭示了输入分布过拟合、边界遗漏、数值溢出和图重放缓存等“假加速”。其加固包含新输入、边界压力、图重放及真实模型trace。B300上相对FlashKDA的2.96×是特定forward算子集合的几何平均，不是本项目服务吞吐。[官方实践](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)

仓库的通用流程不等于所有硬件已有可运行实现；官方wishlist当时只接受B200/B300。具体实现语言、profiler、第三方技能和依赖需要在目标环境逐项核对。[仓库说明](https://github.com/NVlabs/kda)

## 本框架的落地方法

以下为 BestPracticesRSI 的工程约定，不是上游KDA接口，也不要求额外安装插件或启动多Agent。

1. **从已证实热点选算子。** 先完成硬件验收和五向瓶颈诊断。保存真实服务中的调用次数、时间占比、shape/dtype/stride分布与调用位置。没有关键路径证据时，先诊断，不能以“这个算子容易改”为立项理由。
2. **冻结算子契约。** 使用 [任务模板](../../OptimizationRSI/templates/operator-optimization.md)。区分性能基线与正确性reference；原实现也可能有数值问题，不能仅以输出接近原实现证明语义正确。
3. **先计划，再修改。** 在项目 `kernels/<算子>/docs/` 写明候选方向、风险、首个最小改动、精确命令和淘汰条件。草案及执行计划属于本项目，参考库只保留通用方法。
4. **缩短反馈但不缩小合法语义。** 可以先用一个代表shape完成计算核心和局部诊断；此阶段仅筛选，随后必须覆盖契约中的变长、尾块、布局、batch与精度条件。不能将首个shape的成功当作全场景成功。
5. **保留候选谱系。** 每个候选关联父版本、源码哈希、编译参数、实验协议、正确性、逐shape时延和profile。失败也保留原因；不要只保留最终最快代码而丢掉比较依据。
6. **在真实引擎中确认。** 明确候选确实被调用、适用分支覆盖率及fallback比例，再确认模型质量、状态生命周期、SLA和端到端吞吐；随后重新定位瓶颈。局部提升不能直接晋升服务配方。

### 筛选与确认分开

| 阶段 | 可以缩减什么 | 不可改变什么 |
| --- | --- | --- |
| 核心实现筛选 | shape数量、计时轮数、profiling范围 | 合法输入语义与容差的最终要求 |
| 泛化确认 | 按预先冻结的代表矩阵执行 | 不能静默省略失败shape或改评分分母 |
| 引擎确认 | 使用项目已锁定的业务矩阵 | 模型、硬件资源、质量与SLA比较条件 |

### 本项目增加的防伪实验

逐项按算子契约选择并记录不适用原因：固定指针更换数值、不同地址相同数值、连续多次请求、改变合法shape、图重放后换输入、边界mask与极值、状态更新和请求重置。每项保留reference、输出差分及执行路径证据。这里只提出测试要求，不声称已提供自动验证器。

核对计时是否包含实际GPU工作；编译、预热、图捕获与稳态分开。记录寄存器/共享内存、HBM流量、发射间隙及资源争抢；算子效率与模型MFU分别说明口径。不要靠降低精度、减少必要状态写入或隐式调用被契约禁止的外部kernel取得“收益”。允许的库调用由本任务明确约定。

## 产物与Dashboard

建议项目目录：

```text
kernels/<算子>/
├── contract.md
├── workloads.json             # shape身份、来源与覆盖，不复制庞大业务数据
├── docs/draft.md
├── docs/plan.md
├── candidates/<候选ID>/       # 源码、父版本与结果索引
└── reports/                   # 正确性、逐shape性能、profile及引擎确认
```

服务轮次的 `title/summary` 描述实际算子操作，`evidence` 指向契约、局部报告与端到端报告，状态区分筛选/失败/确认。小型汇总可入Git，大体积trace、缓存、原始逐请求数据留在适当存储，保存索引和校验值。

如果这轮改进了验证工具、技能或流程，另写框架变更，填写来源项目、涉及框架及验证证据。KDA方法阅读本身不等于项目已完成算子优化。

## 与AKO及现有方法的关系

KDA适合参考“契约→计划→候选→证据”的组织方式；[AKO](ako-agentic-kernel-optimization.md) 补充轻量harness、跨轮算子档案和独立性能审计。二者都接在本框架“局部验证”环节，服从端到端确认、预算和归档规则。已有 [热替换方法](persistent-engine-forward-hot-reload.md) 仅在状态契约兼容时减少启动开销；[智谱方法](zhipu-infra-agent-dense-feedback.md) 用于组织有诊断价值的反馈。

# 新项目如何填写 Dashboard 数据

本指南供 Codex、Claude Code 等 harness 和操作者执行。新项目启动时读取，随后在每轮实验、硬件复测、知识沉淀和框架修改后同步更新。先保留证据，再填写记录；页面不会替你运行实验或推断优化操作。

## 1. 建立项目的数据目录

```text
projects/<项目>/
├── README.md                         # 模型、硬件、目标及报告入口
├── hardware/
│   ├── acceptance/<批次>/            # 验收报告、原始结果、遥测
│   └── reports/<节点>-<时间>.json     # 结构化硬件报告
├── observability/
│   ├── iterations/<唯一运行ID>.json   # 每次尝试的原始轮次记录
│   ├── trajectory.json               # 单条优化链，可有Prefill/Decode两条指标
│   └── chart-groups.json             # 多配置项目的显式绘图分组
└── runs/<运行ID>/                    # 命令、配置、指标及原始证据
```

`trajectory.json` 和 `chart-groups.json` 按需要选择。一个项目优先选一种：配置分组存在时，图表优先使用分组，不同时叠加两套配置。模板放在 `dashboard/templates/`，不会自动作为实验数据导入；复制后必须替换项目路径、运行 ID、时间及实际内容。

## 2. 每轮记录必须回答“做了什么”

使用 [iteration.json](templates/iteration.json)。原始数据与证据就绪后执行：

```bash
python -m dashboard record iteration --input path/to/round.json
```

| 字段 | 填写要求 |
| --- | --- |
| `project`、`id` | 项目相对路径和唯一运行身份；新尝试、新种子或确认使用新 ID，不覆盖旧记录 |
| `round`、`recorded_at` | 实际原始轮次及含时区的记录时间；不要为绘图重编号原始数据 |
| `title` | 明确的操作，例如“DSpark 草稿数 4→2”，不要只写“优化第二轮” |
| `summary` | 改动前后、改了哪个配置/算子、为什么改、与父候选的区别；结果数值不能代替操作说明 |
| `workload` | Prefill/Decode场景、输入/输出长度、并发、缓存、种子及统计协议；纯文本/图像负载分开 |
| `metrics` | 填真实值与固定单位，缺失填 `null`；明确均值或分位数，不混淆输入/输出吞吐 |
| `status`、`decision` | 计划、筛选、失败、复验和确认如实区分，说明接受/淘汰原因 |
| `limitations` | 重复次数、未通过的质量/SLA、资源或样本不足、配置差异和未完成项 |
| `comparison_key`、`baseline_id` | 只用于严格的同协议基准比较；不能为了画连线而放宽比较协议 |
| `evidence` | 仓库相对路径，指向实际命令、配方、逐请求结果、汇总及报告 |
| `knowledge_refs`、`change_refs` | 分别引用知识路径与框架变更 ID，建立可追溯关联 |
| `knowledge_uses` | 登记实际用过的知识文档路径和用法，供经验卡计算使用次数 |

基线写清原始配方；复验写清沿用哪个候选以及没有新增优化；并发扫描写清实际并发调整，不把它说成代码改进。单点更快不自动成为已确认收益。

**轮次记录与图上测点同批更新。** 新增或更新影响轨迹的实测结果后，立即把对应轮次 ID 补到项目的 `trajectory.json` 或 `chart-groups.json`，并刷新看板确认新点可见、可以点开证据。单条优化链同时更新 `stages` 和各指标的 `points`。图的标题使用轨迹自己的 `description`，在 `note` 说明冻结基线与测量口径。若同一份 Prefill 实测对应多个 Decode 测点，可在该轨迹重复引用同一记录 ID，用 `reuse_from` 填写原始阶段，并在 `operation` 说明共享条件。没有对应实测时填 `null`。多配置项目将测点放进对应配置组。计划、启动进度以及与该图指标口径不同的记录保留在轮次表。确需新图时为它们建立独立的实测指标或场景。

## 记录知识的实际使用

在迭代记录保存以下字段。每个条目说明使用了什么、影响了本轮哪一步，可把依据加入同一记录的 `evidence`。

```json
{
  "knowledge_uses": [
    {
      "ref": "knowledge/methodologies/weaveprofiler-intra-kernel-profiling.md",
      "usage": "用独立插桩副本配对 K/V 发起和等待，核对输出后关闭探针进行候选计时。"
    }
  ]
}
```

- 每个「项目 × 轮次记录 ID × 知识路径」累计一次。同一记录中多处使用写到同一个 `usage`。同一实测点在多条曲线展示时仍计一次。
- 实际用过但试验失败也可登记。仅阅读、搜索命中和历史关联可保留在 `knowledge_refs`，不计次数。旧记录缺少用法时继续展示关联，不自动补造使用数据。
- 「经验沉淀」每张卡显示跨项目的总使用次数。点击次数按项目查看轮次、场景、时间、具体用法，并能进入轮次详情核对证据。

## 每轮诊断必须闭环

按 [主流程](../framework.md#43-优化循环) 执行「瓶颈证据 → 调度／计算／访存／通信／重叠分析 → 优化假设 → 局部验证 → 端到端确认 → 重新定位瓶颈」。使用 [诊断模板](../OptimizationRSI/templates/bottleneck-analysis.md)，在运行目录保存diagnosis-before.md、diagnosis-after.md及原始profile，完成后加入本轮evidence；开始时还没有after报告，就先记录已有证据，后续通过新记录补充，不引用不存在的文件。

五个方向均记录观测或不适用原因；MFU、MBU和算子效率附工作量、硬件分母和计时口径，未测不填值。summary/hypothesis记录从瓶颈到具体操作的理由，decision/limitations记录局部与端到端结果、瓶颈转移和下一步。Dashboard展示已落盘的证据，不会自动计算这些效率或执行诊断门禁。

## 3. 图表统一使用轮次横轴、指标纵轴

- 横轴是**迭代轮次**，不是并发数、配置名称或时间戳。纵轴为实际选中的指标，例如吞吐、TTFT 或 TPOT，注明单位与统计口径。
- 每个点对应原始轮次 ID。图面与悬浮提示只展示轮次和指标，点击后查看**并发、优化操作、指标、判定、限制和证据**。
- 原始编号重复或旧数据统一记为0时，可使用图内 R1、R2… 的展示序号，但必须说明编号含义，保留原始 `round` 和运行身份。
- Prefill 和 Decode 都有优化时必须都展示，分别使用对应指标和纵轴，不只选择记录最多的一条。场景标签不证明这是纯阶段计时。
- 共用迭代步骤时，对齐同一列的操作；某场景没有测量填 `null`，保留断点，不能用0或另一场景的值补齐。
- 分别记录前缀缓存启动设置和正式测量窗口的命中增量。变更缓存设置时重建可比基线，在图注写明适用轮次，并在两种设置之间用空点断开连线。
- 涉及共享状态或共享服务配方、可能同时影响两个场景的改动，在同组种子下同步安排 Prefill 与 Decode 对照，并分别验算各自的门限。

### 一条优化链：使用 trajectory.json

复制 [trajectory.json](templates/trajectory.json) 到项目 `observability/trajectory.json`：

1. `stages` 填共享轮次标签，如“基线 R0”“R1”。
2. `tracks` 分别定义 Prefill、Decode 或其他指标；`metric` 必须是当前 Dashboard 支持的指标键。
3. 每个 `points` 数组与 `stages` 等长；点的 `id` 引用本项目实际轮次，`label` 填并发等简短附注。
4. `operation` 填该点真实操作，例如“将批 token 预算设为16,384”。点击节点时与轮次的 `title/summary` 一起展示，二者须一致。
5. `note` 写明计量/SLA、并发与重复差异、编号和确认边界。不要把不同版本的最终Prefill与旧Decode拼成联合确认。
6. 同一项目下有多套对照时，为每条 `track` 填写对应的 `comparison_key`。Dashboard 校验每个测点的对照键。FA4 的 WeaveProfiler 两条曲线以 PR3109 原版为基线，PR3109 与 PR3132 的历史对照保存在轮次表。

可以参考 [Qwen4 双指标轨迹](../projects/pro6000_qwen3_35b_a3b/observability/trajectory.json)。从 R0 开始的编号用于展示优化链，原始运行轮次保留在详情。

图上优先显示首个和最新实测点的数值，拥挤时自动省略相邻标签。悬停或点击任何测点都能查看数值。

### 多个部署配置：使用 chart-groups.json

复制 [chart-groups.json](templates/chart-groups.json) 到项目 `observability/chart-groups.json`：

1. 明确命名每个配置组，用 `points[].id` 逐条关联测点，不自动截断 `workload` 或 `comparison_key` 来猜分组。
2. **相同部署配方的不同并发测点放在同组**，不能每个并发一张图；参数优化链也可成组，但 `note` 必须说明点间参数变化。
3. 硬件资源、部署拓扑、文本/图像负载或主要配方不同的实验分组，不混合为同配置曲线。
4. 同一记录在分组文件内只引用一次。分组顺序显式给出，图中用 R1、R2… 展示迭代顺序，`label` 保留并发/种子等附注；操作说明来自轮次记录。
5. `default_group` 指向优先展示的一组。选中项目后**一次展示一个配置组**，通过配置与指标选择器切换；全部项目视图只展示其默认组，避免几十张图。
6. 每次新增轮次同时更新分组。未归组记录仍在轮次表中，但图上会提示缺口，不能静默遗漏。

可以参考 [B300显式配置分组](../projects/b300_kimi31pro/observability/chart-groups.json)。绘图分组只管理展示，不能据此判定候选可比或计算确认收益。

## 4. 轮次表按场景区分并分页

填清 `workload`，使 Prefill、Decode、文本、图像等场景能够被识别；同场景描述与严格比较协议应保持一致。不同并发可有各自的测量描述，图上通过显式配置分组归并。

页面支持场景、状态与搜索组合筛选，默认每页10条，可选20/50条；显示总数、范围和页码。筛选变更回到第一页，刷新时保留有效页码。分页只影响表格展示，摘要导出包含全部筛选结果，上方轨迹保留完整历史。

当前 DSV4.1 有专门的 Prefill/Decode 友好标签；新项目应在自己的 `workload` 与轨迹描述中明确填写场景，不能依赖对项目名称或输入长度的猜测。

## 5. 框架演进记录“哪个项目推动了什么改进”

这里记录对 RSI 方法、流程、技能、评估或 Dashboard 的改进，**不是模型性能优化的另一个列表**。使用 [change.json](templates/change.json)：

| 字段 | 填写要求 |
| --- | --- |
| `source_project` | 明确填写推动演进的项目，如 `projects/<项目>`；旧记录缺省时沿用 `project` |
| `frameworks` | 明确填写涉及框架，例如 `ReproduceRSI`、`OptimizationRSI`、`Dashboard`、`Skills` |
| `title`、`summary` | 改进了哪项规则或能力、从什么行为变成什么行为 |
| `rationale` | 哪个项目的什么实验、失败或缺口推动这次修改 |
| `files`、`evidence` | 实际修改的框架文件，以及项目中支持此次演进的证据 |
| `validation`、`status` | 如何验证及尚未覆盖范围；文档实施与GPU效果验证分别表述 |

```bash
python -m dashboard record change --input path/to/change.json
```

通过该轮次的 `change_refs` 引用新变更 ID。页面在**框架演进内**按项目展示“演进的框架 → 具体改变 → 推动原因 → 验证情况”。项目无登记记录时显示缺口；公共改进和未指定来源的记录单列，不能根据证据路径补造项目因果归属。旧记录未填 `frameworks` 时仅按文件路径分类，并注明依据。

## 6. 硬件报告与知识沉淀

硬件报告按 [HARDWARE.md](HARDWARE.md) 和 [hardware.json](templates/hardware.json) 填写，分为规格分析和算力/带宽/通信的实测官标对比。实测要求充分施压目标资源，保留负载扫描、稳态平台、至少三轮重复、全目标覆盖和遥测。口径不符不计算达成率，材料齐全不等于已通过硬件验收。

按 [主流程分类与标签规则](../framework.md#44-跨项目的改进循环) 选择知识目录或项目调研位置，在摘要后填写一行 `**标签**`，并在轮次中关联文档。Dashboard 分类读取归档路径。文档标签用于记录技术主题和适用范围。保留来源和适用条件，外部倍率按外部证据记录。

结项时，在项目归档入口链接独立项目经验文档，并在支持这些结论的来源轮次登记 `knowledge_refs`。在「经验沉淀」中按项目筛选，核对经验分类、有效与无收益或退化项、关联轮次和证据。归档时创建的文档从实际复用时开始计数。 [项目结项归档清单](../framework.md#项目结项归档清单)

## 7. 新增或更新数据后的验收

```bash
python -m dashboard check
python -m dashboard export --output dashboard/artifacts/dashboard.html
```

然后在页面核对：

1. 项目可选，场景与配置没有串组；同配置的测点归并，图数量合理。
2. 轮次横轴、指标名及单位正确；Prefill/Decode都显示，缺失测量留空。
3. 确认本轮新增实测点已出现在正确的轨迹或分组中。**逐点点击**，核对操作说明与实际配方、结果、判定、原始证据一致。
4. 场景筛选、10/20/50分页、空结果、首末页边界和导出正常。
5. 框架演进能回答“哪个项目推动了哪个框架的什么改变”，来源不明的没有被归入具体项目。
6. 实时刷新不丢筛选，窄屏无整页溢出；离线HTML是本轮重新生成的。

只更新数据可等待实时服务刷新；**修改 Dashboard 代码后，执行者应主动重启其本地服务**，核对端口归属后再重启，避免用户仍看到旧版本。默认实时地址为 `http://127.0.0.1:8765/`；`file://` 是离线快照，需重新导出并刷新。更新结束向用户给出实际可访问的入口、已验证项及缺口。

## KernelBench 算子实验

每组 CLI 和模型使用独立项目目录。在项目的 `observability/trajectory.json` 中设置 `operator.cli` 与 `operator.model`，例如 `"cli": "deepseek-harness", "model": "kimi-3.1-pro"`。页面读取这两个字段，不从目录名推断。更换组合时保留旧项目配置，给新项目设置独立的项目 ID 和记录。

`stages` 按候选编号 R0、R1 等排列，首个 track 每轮引用一次候选全档主测量，无成绩填 null。`operator.focus_ids` 是原主线的记录 ID 数组。逐轮记录用 `candidate_label` 关联同轮多条记录，缺省回退到 round。仅在 comparison_key 非空且相同时连接完整轨迹的相邻实测点。局部测试和对照保留在 iterations，不代替候选的全档成绩。

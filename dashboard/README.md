# RSI 迭代观察台

展示每轮优化、沉淀经验与 RSI 自身的变更。页面包含场景/指标趋势、轮次详情、阶段事件、经验来源、变更原因与验证，以及分开的 Git 提交和工作区变动。它只观察仓库记录，不启动实验、不推断门禁、不修改部署。

优化轨迹每次展示一张图。项目可在 `observability/trajectory.json` 指定共享阶段，并用各自的纵轴展示多条指标序列。每条序列定义指标、测量口径和对应阶段的实测记录 ID 与短标签。未指定时展示全部有实测吞吐的场景序列，每组保留独立纵轴与轮次标签，不再只选记录最多的一组。DeepSeek-V4.1-Flash 分别展示 Prefill 场景（8192/1）与 Decode 场景（8192/1024），标签表示输入/输出负载，不能解释为拆分阶段耗时或局部算子吞吐。搜索和状态筛选可在记录表中查找具体轮次。

## 新项目如何填写数据

长轨迹可用「放大横轴」展开，横向滚动时保持纵轴可见。包含多种测量口径的项目可在「选择优化轨迹」切换，默认显示最近有实测的口径。

先阅读 [Dashboard 数据填写指南](DATA_GUIDE.md)。指南统一规定轮次记录、优化操作说明、Prefill/Decode轨迹、多配置归并、分页、项目推动的框架演进、硬件报告与更新后验收。模板位于 [templates/](templates/)，新项目由harness按指南填写并验证，不需要重新摸索项目专属规则。

## 启动与导出

在仓库根目录使用 Python 3.10+，不需要安装第三方包：

```powershell
python -m dashboard serve --host 0.0.0.0 --port 8765
# 本机打开 http://127.0.0.1:8765；局域网设备使用 http://<本机局域网IPv4>:8765；Ctrl-C 停止

python -m dashboard export --output dashboard/artifacts/dashboard.html
# 用浏览器打开该 HTML；离线文件不依赖 CDN 或服务

python -m dashboard check
python -m unittest discover -s tests -p "test_dashboard*.py"
```

实时模式在上一轮更新完成后等 3 秒再检查落盘数据。服务端短时复用快照，并在同一次构建内复用项目路径解析和证据预览。刷新失败或新增不完整记录时保留旧视图和筛选并显示提示；首次载入的无效文件显示在数据提示中。离线快照需要重新导出才更新，导出内容包括来源文档预览，分享前自行查看内容。服务固定监听 loopback，只有页面与快照 API，不提供任意仓库文件访问或记录写入 API。

已有的 `optimization-iterations.csv` 会导入历史观测（当前为 DSV4.1 / PRO 6000 TP4，35 条记录），保留来源行、原始判定和证据 manifest。不会从文件 mtime 补造运行时间、耗时、延迟指标或样本进度；不会将 B300 的外部调研数值当成本地实验成绩。

修改 Python 服务端代码后，使用原监听地址和端口重启 Dashboard，再检查 `/api/snapshot` 是否返回新字段。核对经验计数时，`usage_count` 应与对应卡片的 `uses` 条数一致，并包含刚登记的轮次。更新页面样式或脚本后刷新浏览器。

## 每轮如何记录

复制 [轮次模板](templates/iteration.json)，填写实际内容，创建记录：

```powershell
python -m dashboard record iteration --input C:/path/to/round.json
```

记录写到 `projects/<项目>/observability/iterations/<id>.json`。同目录临时文件写完后原子发布；已有 ID 不覆盖。重试或后续判定使用新 ID，如 `round-001-attempt-02`，并在说明中引用前次 ID；该视图的计数单位是记录，既不去重合并独立尝试，也不将其当作已确认优化数。

`schema_version=1`；`id`、`project`、非负整数 `round`、含时区的 `recorded_at`、`title`、`workload` 与 `status` 必填。可选 `summary`、`hypothesis`、`decision`、`limitations` 用于展示意图、判定与边界。状态可用：

`baseline / planned / running / observed / confirmed / inconclusive / not_promoted / failed / cancelled`

`metrics` 使用固定单位。`throughput_tok_s` 为来源定义的 tok/s，`output_tok_s_per_gpu` 为每卡输出 tok/s，`ttft_ms` 和 `itl_ms` 为毫秒，`tpot_ms` 为 ms/token。`accuracy_pct` 为 0 到 100 的原生准确率百分数，详情用百分点显示与同协议基线的差值。缺失值填 `null`。统计口径写入 workload、comparison_key、limitations 与证据协议，不同口径使用各自的 comparison_key。

只有同 project、workload 和非空 `comparison_key`，且 `baseline_id` 明确引用本项目的基线记录，详情才计算对应指标的数值差异；结果只标为“相对基准观测差异”，不自动判定性能晋级。`comparison_key` 应冻结模型/硬件资源、负载、统计与缓存协议，不能只填模型名。

`stages` 是可选数组，每项为 `name`、`status`，及可选的 `started_at/finished_at`（含时区）。仅有成对时间才展示完成耗时，运行状态可展示已耗时。未记录的执行事件显示未知，不按轮次、日志大小或耗时生成百分比。

`evidence` 是存在于仓库内的相对路径数组。`knowledge_refs` 引用知识文档的仓库相对路径，`change_refs` 引用框架变更 ID；不存在的关联显示数据提示。历史 CSV 没有这些字段时，不根据相似标题猜测关联。

历史数据需要补关联时，在 [associations.json](associations.json) 显式指定来源文件、原始轮次标签、场景和关联，不改写原始 CSV。本次仅将两条 `40–41确认` 记录关联到项目级测量知识，并标注“经验索引而非单轮因果归因”。

## 经验和框架变更

- `knowledge/{confirmed,failures,hypotheses,methodologies}/**/*.md` 自动形成经验卡片；类别表示文档归档身份，仍需阅读原文限定条件。`projects/**/research/*/REPORT.md` 另标为“项目调研”。
- 框架修改使用 [变更模板](templates/change.json)，执行 `python -m dashboard record change --input C:/path/to/change.json`，保存到 `core/evolution/changes/<id>.json`。
- 变更状态为 `proposed / implemented / validated / reverted`。记录变更说明、原因、文件、验证与证据；“已实施文档”不等于“已验证 GPU 效果”。
- Git 提交与未提交变动独立展示，只覆盖框架、技能、策略与 dashboard 路径。自动读取 Git 不会自动创建语义变更、推断变更原因或证明改进。

项目筛选保留跨项目经验/变更，项目专属记录按归属过滤。详情可以在轮次、知识和框架记录间跳转。来源以纯文本预览，包含完整 SHA256；大于 120 KB 的文档只预览前部。截图与 HTML 中的历史趋势均为仓库实有观测，不是演示或本次 GPU 运行。

## InferRSI 参考与实现范围

参考 [InferRSI dashboard 文档](https://github.com/InferMatrixLab/InferRSI/blob/45b11dbbcb39f9c39bac40a36da1141814976f59/docs/dashboard.md) 的只读、证据追溯与离线/实时双模式，以及 [issue #345](https://github.com/InferMatrixLab/InferRSI/issues/345) 的逐轮说明与工作流需求。参考版本 `45b11dbbcb39f9c39bac40a36da1141814976f59`。本实现独立编写，适配本仓库数据；不是 InferRSI 内置 dashboard，也未复制它的运行器或接入 SSH。

目前接入历史 CSV 和本项目显式 JSON 记录。GPU runner、AgentX、远程 SSH、自动经验提炼、自动审批准入与逐样本进度没有因页面存在而实现；执行者需按契约落盘。新增 runner 后沿用同一记录入口即可被实时视图读取。

本次实际检查和浏览器结果见 [验证记录](VALIDATION.md)。

## 硬件测试报告

新增「硬件报告」页，分为规格分析与算力/带宽/通信实测官标对比。填写和满载证据要求见 [HARDWARE.md](HARDWARE.md)，模板见 [hardware.json](templates/hardware.json)。已有验收原文自动接入；满载材料不完整时列出缺口，不从利用率或正确性通过推断打满。

## 轮次场景与分页

轮次表可按场景与状态组合筛选；DeepSeek的8192/1、8192/1024分别标注Prefill、Decode场景。默认每页10条，可选20或50条，显示总数、当前范围与页码。切换项目、场景、状态、搜索或每页条数时回到第一页；实时刷新保留有效页码，结果减少时收敛到末页。轮次表筛选不裁剪上方完整轨迹，导出摘要包含全部筛选结果而非仅当前页。

## 框架演进的项目归属

演进页按来源项目分组，可组合筛选来源项目与涉及框架。每条记录展示项目、框架模块、改动说明、文件和验证；详情与摘要导出保留相同归属。`source_project` 可显式记录触发演进的项目；缺省时沿用已有 `project`。两者均未填写时标为「全局框架 · 未指定来源项目」，不从实验文件猜测因果来源。`frameworks` 可显式填写 DeepResearchRSI、ReproduceRSI、OptimizationRSI、Dashboard 等名称；旧记录缺省时按变更文件路径分类，并明确标注分类依据。全局记录仍可在项目视图中查看，可用来源筛选单独排除。

## 每个项目推动的框架演进

在「框架演进」中按项目展示其推动的框架模块、具体改变、推动原因和验证情况。项目没有登记记录时明确显示缺口；公共改进和来源未登记的变更单列，不将模型性能调优直接算成框架改进。来源以source_project（缺省project）显式记录为准，不根据证据涉及的项目猜测因果。可筛选项目和框架，点击变更查看关联轮次与证据。

## 多配置项目的绘图分组

B300 使用项目 observability/chart-groups.json 显式归并配置的测点，不从带有并发数的workload文本或comparison_key自动截断分组。选中B300项目后，一次展示一个配置组，可切换配置和指标；全项目视图只展示该项目默认组，避免几十张单点图。并发扫描、参数迭代链、文本/图像与不同部署配方分别注明，横轴为测点顺序。分组不修改比较协议、基线身份或晋升判定。新增轮次未登记到分组时在图下注明，仍可在轮次表查看。

## 迭代轮次与优化操作

迭代图横轴展示轮次，纵轴展示选中的吞吐、延迟等指标。B300绘图分组按记录顺序显示R1、R2…，仅为组内展示序号，不重写原始round；原始轮次、并发及配置在节点详情保留。点击节点显示本轮优化操作的标题、具体说明、实际指标、结果判定和原始证据。并发扫描只说明实际扫描或调整，不宣称每个点都进行了代码优化。DSV4.1保留历史轮次编号与Prefill/Decode两个场景。

## 完整方法参考

早先的InferRSI Dashboard参考版本与范围保留不变。新增 [InferRSI优化方法](../knowledge/methodologies/inferrsi-evidence-driven-optimization.md) 说明冻结协议、独立复测、内外循环与交付语义；新增 [WeaveProfiler方法](../knowledge/methodologies/weaveprofiler-intra-kernel-profiling.md) 说明内部流水线观测、可信度与无探针确认。方法文档可作为经验卡展示，不代表本Dashboard已集成上述执行器或profiler。

默认监听 `0.0.0.0` 以供局域网访问；`0.0.0.0` 是监听地址，浏览器需使用服务器实际IP。仅本机访问可设置 `--host 127.0.0.1`。Windows防火墙需允许对应TCP端口的局域网入站访问；页面保持只读且没有登录验证，应仅向可信网络开放。

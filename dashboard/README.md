# RSI 迭代观察台

展示每轮优化、沉淀经验与 RSI 自身的变更。页面包含场景/指标趋势、轮次详情、阶段事件、经验来源、变更原因与验证，以及分开的 Git 提交和工作区变动。它只观察仓库记录，不启动实验、不推断门禁、不修改部署。

## 启动与导出

在仓库根目录使用 Python 3.10+，不需要安装第三方包：

```powershell
python -m dashboard serve --port 8765
# 打开 http://127.0.0.1:8765；Ctrl-C 停止

python -m dashboard export --output dashboard/artifacts/dashboard.html
# 用浏览器打开该 HTML；离线文件不依赖 CDN 或服务

python -m dashboard check
python -m unittest discover -s tests -p "test_dashboard*.py"
```

实时模式每 3 秒检查落盘数据，保留筛选。刷新失败或新增不完整记录时保留旧视图并显示提示；首次载入的无效文件显示在数据提示中。离线快照需要重新导出才更新，导出内容包括来源文档预览，分享前自行查看内容。服务固定监听 loopback，只有页面与快照 API，不提供任意仓库文件访问或记录写入 API。

已有的 `optimization-iterations.csv` 会导入历史观测（当前为 DSV4.1 / PRO 6000 TP4，35 条记录），保留来源行、原始判定和证据 manifest。不会从文件 mtime 补造运行时间、耗时、延迟指标或样本进度；不会将 B300 的外部调研数值当成本地实验成绩。

## 每轮如何记录

复制 [轮次模板](templates/iteration.json)，填写实际内容，创建记录：

```powershell
python -m dashboard record iteration --input C:/path/to/round.json
```

记录写到 `projects/<项目>/observability/iterations/<id>.json`。同目录临时文件写完后原子发布；已有 ID 不覆盖。重试或后续判定使用新 ID，如 `round-001-attempt-02`，并在说明中引用前次 ID；该视图的计数单位是记录，既不去重合并独立尝试，也不将其当作已确认优化数。

`schema_version=1`；`id`、`project`、非负整数 `round`、含时区的 `recorded_at`、`title`、`workload` 与 `status` 必填。可选 `summary`、`hypothesis`、`decision`、`limitations` 用于展示意图、判定与边界。状态可用：

`baseline / planned / running / observed / confirmed / inconclusive / not_promoted / failed / cancelled`

`metrics` 使用固定单位：`throughput_tok_s`（来源定义的 tok/s）、`output_tok_s_per_gpu`（输出 tok/s/GPU）、`ttft_ms`、`tpot_ms`（ms/token）、`itl_ms`。缺失值填 `null`；不要混入秒或用 mean 替代 p90。统计口径写入 workload、comparison_key、limitations 与证据协议；不同统计口径必须使用不同 comparison_key。当前 UI 不自动换算来源指标。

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

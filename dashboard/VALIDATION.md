# Dashboard v1 验证记录

日期：2026-12-03（Asia/Shanghai）。此处是 Dashboard 软件验证，未启动模型/GPU 实验。

## 自动化检查

```text
python -m unittest discover -s tests -p test_dashboard.py -v
14 tests passed

python -m dashboard check
projects=3, iterations=35, knowledge=11, changes=5, warnings=[]

python -m dashboard export
dashboard/artifacts/dashboard.html
```

覆盖：未知指标与真实零值分离；历史原始判定与来源行保留；研究不转为本地性能；不可覆盖/原子发布；身份、时间、路径、数字与确认记录证据约束；部分JSON与断引用可见；显式历史关联及其边界；快照版本稳定；文档内容无法跳出 JSON script；HTTP 仅提供只读页面和快照。

## 浏览器检查

使用本机 Edge / Playwright headless，桌面 1440×1100 与窄屏 390×844：

- 主页面渲染 35 条历史观测，浏览器无 pageerror。
- 状态筛选得到 2 条已确认记录；TwoShot 搜索得到 4 条记录。
- 审阅可查看未知指标、原始判定、来源CSV行与manifest；源文档作为纯文本预览。
- 两条确认记录通过人工索引关联项目测量知识，能双向跳转，并显示“项目级经验索引，非单轮因果归因”。
- 经验视图 11 张卡片、框架变更 5 条；Git提交与工作区变动分开显示。
- 注入测试用 API 刷新响应后，项目、状态和搜索筛选保持；注入断连时保留旧视图并显示重试状态。注入只发生在浏览器请求拦截中，没有向仓库写入虚构实验。
- 摘要导出生成本地 Markdown。
- 离线HTML渲染35条记录，HTTP请求数为0；窄屏页面没有整页横向溢出。
- 更新后的架构SVG通过XML解析，包含Dashboard只读观察层。

截图与离线HTML位于忽略提交的 `dashboard/artifacts/`；可用文档中的命令重新生成。Git工作区数量会随后续修改变化，不作为固定测试期望。

## 范围

没有接入远程SSH、GPU runner、自动经验提炼或自动晋级。35条历史记录来自仓库CSV，新的B300本地实验保持空白。页面不会为缺失阶段编造时间/进度，也不会把外部调研成绩或微基准倍率变成本项目性能结论。

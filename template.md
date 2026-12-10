# 说明

这里记录的是使用这个仓库的模板prompt，可以发送给Codex、Claude Code等harness。

指定测试方法时，可以写「使用基准 2，分别搜索 Prefill 和 Decode 的最大达标并发」。可选协议与复跑入口见 [测试基准模块](benchmarks/README.md)。

```
任务说明：基于固定分块的1p1d部署方法，进一步使用BestPracticesRSI框架优化推理性能。
任务目标：使用AgentX测试，固定seed，满足SLA：ttft<=10s，tpot<=50ms的情况下，优化并发，输入输出吞吐以及QPS。
注意事项：
- 注意同步优化RSI整体框架
- 项目归档时交付独立项目经验文档，记录有效做法、未晋级方向、适用边界和可复核证据，关联来源轮次并核对 Dashboard
- 注意同步更新dashboard：先读 dashboard/DATA_GUIDE.md，按统一模板记录轮次、轨迹与项目推动的框架改进，更新后逐点检查；修改Dashboard代码后重启服务
- 不到我预定的时间，不要停止优化
使用环境：
- 目前有5台机器，今天10点之后会放出两台机器，在上述机器上进行实验，在下周一7点前释放机器。
```

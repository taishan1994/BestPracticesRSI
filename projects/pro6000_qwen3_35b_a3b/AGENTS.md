使用D:\github\BestPracticesRSI帮我完成任务。

1. 先用DeepresearchRSI帮我调研目前PRO6000SE部署Qwen4-35B-A3B，然后选择一个效果最好的部署方法（单机部署）作为我们的baseline。
2. 如果存在外部最佳方案，则使用ReproduceRSI复现它的方案，如果没有的话我们需要进行day0适配。
3. 在复现或者day0适配的基础上，使用OptimizationRSI进一步去优化推理性能。

注意事项：

- 同步优化推理性能以及整体RSI框架。
- 注意更新dashboard。
- 每轮优化只测一次 Prefill 和 Decode，沿用同轮配置与种子。轮次记录与看板测点同批更新，并发在点击详情中展示。
- 没有权重的话先去下权重。

特别注意：

- 持续优化，我没让你停止，不要停止。

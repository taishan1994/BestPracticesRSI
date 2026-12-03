# BestPracticesRSI
用于模型部署推理优化的最佳实践RSI。

[DeepSeek-V4.1-Flash 四卡优化结项](projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/README.md) · [相关优化与测量知识](knowledge/confirmed/dsv41-sm120-tp4-optimization-and-measurement.md)

[启动新项目并使用 OptimizationRSI](OptimizationRSI/README.md) · [查看整体框架](framework.md)

[RSI 迭代观察台 Dashboard](dashboard/README.md)：在仓库根目录运行 `python -m dashboard serve --port 8765`，打开 `http://127.0.0.1:8765`，查看每轮优化、经验与框架变更；支持导出离线 HTML。

[参考方法论 · 从华为昇腾 DeepSeek 部署实践提炼优化流程](knowledge/methodologies/ascend-deepseek-deployment.md)

[参考方法论 · 沐曦参与的异构 PD 推理与 KV 状态管理](knowledge/methodologies/metax-heterogeneous-pd-serving.md)

[参考方法论 · SGLang 与蚂蚁 H20 部署、专家均衡和通信计算重叠](knowledge/methodologies/sglang-antgroup-h20-deepseek.md)

[参考方法论 · DaoCloud vLLM SLA 达标、profile 诊断与组合回归](knowledge/methodologies/daocloud-vllm-deepseek-v32-sla.md)

[参考方法论 · Together Compiler 与 SGLang 常驻引擎、forward 热替换](knowledge/methodologies/persistent-engine-forward-hot-reload.md)

[参考方法论 · 智谱 Infra Agent 密集反馈与优化骨架](knowledge/methodologies/zhipu-infra-agent-dense-feedback.md)

[参考方法论 · SEIS 跨轮继承、研究检查点与评估审计](knowledge/methodologies/seis-self-evolving-inference-systems.md)

[2026-12-03 仓库更新记录](docs/updates/2026-12-03.md)

开始项目前，先执行 [GPU 硬件验收技能](skills/gpu-hardware-acceptance/SKILL.md)。项目必测项全部通过后，才进入调研、复现和优化。异常、待确认或未测时，先排查并复测。

[FA4 PR3109 与 PR3132 测试归档](projects/FA4/archive/2026-11-23/README.md) · [FA4 测量知识](knowledge/confirmed/fa4-sm120-operator-measurement-and-archiving.md)

# 说明

**这个RSI主要是用于做什么的？**

给你一个模型和给定硬件，在该硬件下部署该模型的最佳实践是什么。-->**DeepResearchRSI**调研外部该模型在该硬件条件下部署的最佳实践。-->**ReproduceRSI**针对这个最佳实践进行复现。-->**OptimizationRSI**针对别人的最佳实践进行优化。

**如何定义你的实践就是最佳实践？**

在给定输入输出，满足SLA的情况下：

| 相对基准的有效吞吐提升 | 评价等级     | 是否足以支持最佳实践主张         |
| ---------------------- | ------------ | -------------------------------- |
| 0～5%                  | 微小优化     | 不足以单独证明                   |
| 5～10%                 | 有效优化     | 可以说明有所改进                 |
| 10～20%                | 显著优化     | 有较强竞争力                     |
| **20～30%**            | **领先优化** | **有充分理由提出领先方案**       |
| 30～50%                | 大幅领先     | 很有说服力                       |
| 50% 以上               | 卓越优化     | 如果测试公平，属于非常突出的结果 |

三级SLA：

- **InferX Base:** TTFT <= 2s, TPOT <= 70 ms
- **InferX Pro:** TTFT <= 1.5s, TPOT <= 50 ms
- **InferX Max:** TTFT <= 1s, TPOT <= 30 ms

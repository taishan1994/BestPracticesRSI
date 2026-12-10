# R42 混合批次 Decode 优先调度正式配对

双方使用 GPU 2、种子 1021、相同请求集和 CUDA Graph 服务配置。每侧 810 条请求均达到指定输出长度。正式运行窗口的四组前缀缓存命中计数均为 0。Prefill 平均 TTFT 门限为 2,000 ms，Decode 平均 TPOT 门限为 30 ms。 [基线与假设](r42-mixed-cadence-before.md) · [正式配对](mixed-decode-cadence-service.json)

| 场景 | R41 对照吞吐（token/s） | R42 候选吞吐（token/s） | 变化 | 平均延迟 |
| --- | ---: | ---: | ---: | --- |
| Prefill | 36,182.70 | 36,167.65 | -0.04% | TTFT 1,747.36 → 1,748.19 ms |
| Decode | 2,455.03 | 2,438.13 | -0.69% | TPOT 27.80 → 27.94 ms |

模型加载后显存 38.39 → 38.39 GiB，可用 KV 缓存 48.74 → 48.74 GiB。候选正式日志记录了 Decode 优先步。纯 Prefill 负载低于触发门限。候选在两项延迟门限内完成。Prefill 吞吐差异为 −0.04%，Decode 吞吐下降 0.69%，平均 TPOT 增加 0.14 ms，后续请求平均 TTFT 增加 31.45 ms。保留 R41 作为下一轮基线。 [画像诊断](r42-mixed-cadence-profile.json)

首批 73 条请求平均 TTFT 9486.64 → 9482.30 ms，平均 TPOT 28.99 → 29.35 ms。后续 657 条请求平均 TTFT 535.85 → 567.30 ms，平均 TPOT 27.66 → 27.78 ms。按结果文件写入时间估计的 Decode 测量窗口内有 140 条优先步日志。 [按请求阶段的统计](r42-mixed-cadence-decode-phases.json)

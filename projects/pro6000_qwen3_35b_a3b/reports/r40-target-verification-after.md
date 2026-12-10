# R40 主模型 INT8 词表与贪心验收正式配对

双方使用 GPU 2、种子 1021、相同请求集和 CUDA Graph 服务配置。每侧 810 条请求均达到指定输出长度。正式运行窗口的四组前缀缓存命中计数均为 0，两项平均延迟均达标。 [基线与假设](r40-target-verification-before.md) · [正式配对](target-int8-service.json)

| 场景 | R36 对照吞吐（token/s） | R40 候选吞吐（token/s） | 变化 | 平均延迟 |
| --- | ---: | ---: | ---: | --- |
| Prefill | 36,020.60 | 36,259.38 | +0.66% | TTFT 1,754.77 → 1,743.50 ms |
| Decode | 2,448.72 | 2,439.00 | -0.40% | TPOT 27.83 → 27.90 ms |

模型加载后显存 37.90 → 38.39 GiB，可用 KV 缓存 49.23 → 48.74 GiB。候选在服务启动阶段完成两种投影形状的预热，正式 Decode 日志记录了 292 行派发。单 token Prefill 不涉及这条验证路径，Prefill 变化按本轮实测记录。Decode 吞吐下降 0.40%，TPOT 增加 0.08 ms，模型需要额外 0.49 GiB 显存。保留 R36。 [同批审计](target-int8-service-audit.json)

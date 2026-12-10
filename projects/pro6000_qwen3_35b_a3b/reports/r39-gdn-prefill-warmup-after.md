
# R39 GDN Prefill 启动预热正式配对

双方使用 GPU 2、种子 1021、正式 CUDA Graph 配置和相同请求集。每侧各有 810 条请求达到指定长度，两项延迟达标，Prefix Cache 关闭且命中为零。 [基线与假设](r39-gdn-prefill-warmup-before.md) [正式配对](gdn-prefill-state-warmup-service.json)

| 场景 | R36 对照吞吐 | R39 候选吞吐 | 变化 | 平均延迟 |
| --- | ---: | ---: | ---: | --- |
| Prefill（输入 token/s） | 36,244.51 | 36,253.46 | +0.02% | TTFT 1,744.41 → 1,742.90 ms |
| Decode（输出 token/s） | 2,468.39 | 2,452.27 | −0.65% | TPOT 27.61 → 27.78 ms |

目标非上下文并行内核在候选启动阶段编译 12.57 秒，并于正式遥测开始前约 98 秒完成。正式窗口中没有再次编译这一特化。Decode 首 73 条请求的平均 TTFT 为 9,462.35 → 9,473.80 ms，其余 657 条为 530.67 → 558.90 ms。预热解决了 R38 首批编译停顿，固定窗口内 Decode 吞吐仍低于本轮对照，保留 R36。 [正式编译时序](gdn-prefill-state-warmup-formal-jit.json)

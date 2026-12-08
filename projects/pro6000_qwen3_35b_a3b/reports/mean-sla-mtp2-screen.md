# Qwen4 单卡固定长度 MTP2 筛选

在同一张 RTX PRO 6000 SE 上，用原官方 MTP3 配方作对照，候选只将投机草稿深度降至 2。每点依照 DeepSeek V4.1 Flash 的固定长度协议，正式请求数为并发的 10 倍，按平均延迟门槛筛选。

| 负载 | MTP3 最高达标实测点 | MTP2 最高达标实测点 | 吞吐变化 |
| --- | --- | --- | ---: |
| 8,192 → 1，平均 TTFT ≤ 2,000 ms | C2，32,732.04 输入 token/s，493.36 ms | C2，32,650.55 输入 token/s，494.61 ms | −0.25% |
| 8,192 → 1,024，平均 TPOT ≤ 30 ms | C47，1,652.26 输出 token/s，26.49 ms | C43，1,566.81 输出 token/s，25.74 ms | −5.17% |

MTP2 的 20 个并发点共完成 4,060 条正式请求。两侧原始请求的长度、延迟均值、吞吐及缓存命中增量通过复算。C32、C40 与 C44 的配对解码吞吐分别下降 14.81%、20.72% 与 19.77%。在 C64，MTP2 输出吞吐提升 16.04%，平均 TPOT 为 33.99 ms，超过 30 ms 门槛。保留 MTP3 作为固定长度场景的基准。

在线样本中，C40 每次草稿平均接受 token 数约从 MTP3 的 1.91 降至 MTP2 的 1.54，采样窗口都未观测到请求抢占。该结果支持检查投机接受和批调度，无法单独归因。SPEED-Bench 的自然结束和采样设置不同，相关筛选结果继续单列。

## 证据

- MTP3 运行 `runs/mean-sla-mtp3-20261207T154935Z-rUgleK`
- MTP2 运行 `runs/mean-sla-mtp2-20261207T163519Z-nKIWqL`
- 筛选目录 `runs/mean-sla-mtp2-screen-20261207T155108Z-WhYEbf`
- [比较结果](mean-sla-mtp2-comparison.json) SHA256 `c49e8a858ef85a3f5067888d9740822d194ea7fee50507c445690235d840d3f8`
- MTP2 在线采样 `online-scheduler-samples.jsonl` SHA256 `aebd24958d08844bf9bba413b907e13f8126bbf6f038f18596f74b4aa7109331`

# Qwen4 单卡 MTP4 筛选

以确认后的 MTP3 / 16,384 批 token 预算为对照。候选只将草稿深度从 3 提到 4，保留原镜像、权重、GPU 和调度。两配置使用同一 seed 1003 请求序列，分别在 C8 prefill 和 C47 decode 测量。

| 负载 | 吞吐，MTP3 → MTP4（token/s） | 变化 | 平均延迟（ms） |
| --- | ---: | ---: | ---: |
| 8,192→1，C8 | 34,093.78 → 34,027.99 输入 | −0.19% | TTFT 1,858.73 → 1,862.41 |
| 8,192→1,024，C47 | 1,772.77 → 1,722.70 输出 | −2.82% | TPOT 24.75 → 25.35 |

两档均达标，候选 550 条正式请求通过实际长度和零新增前缀缓存命中校验。锚点计数窗口中，第四个草稿位置验证 151,846 次，接受 47,423 次，接受率为 31.23%。计数包含每档的预热。第四位置的接受未转化成该轮解码收益。此项是跨时段同种子筛选，后续保留 MTP3。

下一轮仅将长 prefill 的单次调度上限从默认的无独立上限调整为 4,096 token，批 token 预算仍为 16,384。单请求独占一批时依照运行时逻辑处理。对照 C8 和 C47，检验长输入吞吐与混合批次解码延迟。

- [对照 JSON](mean-sla-mtp4-comparison.json) SHA256 `af52a0a7c122b6c3b68bb85e72fdd13ecd872e36e6be34c9fe00951ed0175bc2`。
- 筛选目录 `runs/mean-sla-mtp4-screen-20261207T201523Z-rwoPHi`。
- 原始 MTP 计数文件位于 `runs/mean-sla-mtp4-20261207T201541Z-fobQyO/speculative-{before,after}.prom`。
- 长 prefill 调度对照 `runs/mean-sla-prefill-chunk4k-screen-20261207T202810Z-beZOK4`，进程 1610459。

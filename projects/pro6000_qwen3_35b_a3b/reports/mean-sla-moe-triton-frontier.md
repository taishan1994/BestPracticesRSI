# Qwen4 单卡 Triton MoE 解码并发搜索

负载为 8,192→1,024，正式请求数为并发的 10 倍，平均 TPOT 阈值 30 ms。两侧均为 MTP3、16,384 批 token 和同一 seed 1001。候选只将 MoE 由 auto 改为 Triton。Triton 侧 8 个并发点共 1,850 条正式请求，实际长度、缓存增量和延迟均通过复算。

| 并发 | 输出吞吐，auto → Triton（token/s） | 变化 | 平均 TPOT，auto → Triton（ms） |
| --- | ---: | ---: | ---: |
| 58 | 1,814.85 → 2,012.16 | +10.87% | 29.84 → 27.04 |
| 64 | 1,839.62 → 2,062.30 | +12.10% | 32.51 → 28.99 |

Triton 的 C64 达到本轮最高已测合格吞吐。Auto 的 C64 实测超过 30 ms，本表保留为同并发诊断。Triton C64 距门槛 1.01 ms，属于一次正式筛选。已启动上界扩展，从独立重启后的 C64 复测起，继续测试 C72，必要时扩展至 C80 并细搜越线区间。

上界扩展中，C64 再次达标，为 2,073.96 输出 token/s、平均 TPOT 28.85 ms。C65 的平均 TPOT 为 29.53 ms，达到了本轮最高合格并发。C66、C68 和 C72 超过门槛。复算了五个测点的 3,350 条正式请求。三个新 seed 的复验覆盖 C64 和 C65。

- [并发结果 JSON](mean-sla-moe-triton-frontier.json) SHA256 `200fd468a11ee39e2c7c44fe0fb462bdf3e598deb776db092d5b39e5fbafc5af`。
- 原始运行 `runs/mean-sla-moe-triton-frontier-20261207T214952Z-GsdLlJ`。
- [上界扩展结果](mean-sla-moe-triton-upper-frontier.md)。
- [C47 三对复验](mean-sla-moe-triton-verification.md)。

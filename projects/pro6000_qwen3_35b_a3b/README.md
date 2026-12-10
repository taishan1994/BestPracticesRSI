# Qwen4-35B-A3B · RTX PRO 6000 SE 单卡

**2026-12-10 结项。** 固定 8K 优化轨迹从 R0 到入选的 R41，两个 SLA 达标测点的 Prefill 和 Decode 吞吐分别提高 10.73% 和 48.99%。关缓存同并发对照的增益分别为 1.98% 和 4.43%。相对原始 R0，Local Inference Lab 的合格 Decode 格子提升 10.35%–28.40%，开启前缀缓存的 AgentX C20 输出吞吐提升 15.59%。[结项归档与完整对照](reports/closeout-20261210.md)

本项目在 GPU 0 部署 Qwen4-35B-A3B FP8，使用 vLLM、TP1、NVFP4 KV 和 MTP3。[基准部署与复现步骤](configs/reproduction-recipe.md)

| 固定长度负载 | 实测配方 | 实测结果 |
| --- | --- | --- |
| Prefill 8,192→1，C8，平均 TTFT ≤2,000 ms | 16,384 批 token，Auto MoE | 34,181.17 输入 token/s，平均 TTFT 1,855.16 ms。三次复验均达标。 |
| Decode 8,192→1,024，C64，平均 TPOT ≤30 ms | 16,384 批 token，Triton MoE，GDN BF16 | 历史三组均达标，平均 2,237.74 输出 token/s，平均 TPOT 26.67 ms。 |
| Decode 8,192→1,024，C72，平均 TPOT ≤30 ms | 同上 | 单轮 2,283.08 输出 token/s，平均 TPOT 29.51 ms，与同批 C66 相比吞吐增加 2.68%。 |

- [批 token 预算配对](reports/mean-sla-bt16k-verification.md) · [Prefill 与 Decode 后端配对](reports/mean-sla-moe-triton-verification.md) · [GDN BF16 与并发结果](reports/gdn-bf16-verification.md)
- [官方 vLLM CLI 四并发复测](reports/pr72211-random-8k-protocol.md)，附硬件差异、原始结果和校验值
- [GDN BF16 筛选和 GPQA 精度对照](reports/gdn-state-dtype-protocol.md)
- [Prefill 调优计划](reports/optimization-plan.md) · [固定长度测试协议](benchmarks/mean-sla-frontier.md)

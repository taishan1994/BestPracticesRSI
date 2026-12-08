# Qwen4 SM120 单卡 MoE 后端与请求延迟

RTX PRO 6000 SE 单卡运行 Qwen4-35B-A3B FP8 时，MoE 后端的吞吐收益随请求场景变化。相同镜像和权重、TP1、MTP3、16,384 批 token 的三对独立部署中，强制 Triton 后端使 8,192→1,024、C47 的输出吞吐配对几何均值提高 7.66%。8,192→1、C8 的输入吞吐减少 3.34%。服务配置可按实测目标选择后端。 [三对复验证据](../../projects/pro6000_qwen3_35b_a3b/reports/mean-sla-moe-triton-verification.md)

并发搜索要分别记录吞吐最佳达标点和最高实测达标并发。相同种子的上界筛选里，C64 为 2,073.96 输出 token/s，平均 TPOT 28.85 ms。C65 平均 TPOT 29.53 ms，吞吐为 2,059.54 token/s。C65 在后续独立复验有一组超过 30 ms，说明边界筛选达标仍要独立重启复验。 [并发筛选证据](../../projects/pro6000_qwen3_35b_a3b/reports/mean-sla-moe-triton-upper-frontier.md)

固定长度闭环压测的正式平均延迟包含首批集中提交和随槽位释放补入的后续请求。Seed 1009 的 C65 中，首批平均 TPOT 31.51 ms，后续平均 29.94 ms，整轮平均 30.10 ms。按客户端提交顺序拆分可定位首批和持续补入阶段的差异。正式门限使用完整请求集，调度器实际批形状用画像确认。 [请求延迟证据](../../projects/pro6000_qwen3_35b_a3b/reports/mean-sla-decode-request-latency.md)

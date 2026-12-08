# Qwen4 单卡 Triton MoE 独立复验

两套配置均为 MTP3、16,384 批 token 预算，唯一变量是将 MoE 后端由 auto 改为 Triton。三对分别使用 seed 1002、1003、1004，各侧独立启动并完成相同冒烟。第二对运行顺序相反。六次共 3,300 条正式请求，实际长度和前缀缓存增量均通过逐点复算。

| 负载 | 并发 | 吞吐算术均值，auto → Triton（token/s） | 配对吞吐比几何均值 | 各对变化范围 | 平均延迟，auto → Triton（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192→1 | 8 | 34,181.17 → 33,039.99 输入 | −3.34% | −3.63% 至 −3.18% | TTFT 1,855.16 → 1,916.04 |
| 8,192→1,024 | 47 | 1,771.25 → 1,906.95 输出 | +7.66% | +6.15% 至 +9.24% | TPOT 24.82 → 22.93 |

两套配置在所测两个并发点均三次达标。固定长度 C47 解码可以采用 Triton；C8 prefill 保留 auto，吞吐和平均首 token 延迟均更好。Triton 的高并发边界仍需按同协议测量。另一个单参数候选仅切换 GDN 内核，保留 auto MoE，便于判断独立影响。

Triton 的解码并发搜索已排队。沿用固定 8,192→1,024、seed 1001、N=10C 和平均 TPOT ≤30 ms。在计划的 C1–C64 范围倍增并细搜，另外保留 C58 同并发对照。C64 若仍达标，将记录为本轮搜索上限。该轮使用已通过独立复验的容器，在 GDN 对照释放 GPU 后接续。

- [独立复验 JSON](mean-sla-moe-triton-verification.json) SHA256 `51bac3db1ef0ff23da2261cacbef8bee3f6950db22b93698dd421a66250471f0`。
- 三对目录 `runs/mean-sla-moe-triton-verification-20261207T210216Z-IHhGYK`。
- GDN 对照 `runs/mean-sla-gdn-triton-screen-20261207T211804Z-zZgYRg`。
- Triton 解码搜索 `runs/mean-sla-moe-triton-frontier-20261207T214952Z-GsdLlJ`，进程 1671536。

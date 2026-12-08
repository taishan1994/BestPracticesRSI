# Qwen4 单卡 GDN Triton 筛选

保持 auto MoE、MTP3 和 16,384 批 token 预算，只将默认 CUDA GDN 投机解码路径切换到 Triton。容器环境显式设置 `VLLM_GDN_DECODE_KERNEL=triton`，运行时日志确认选择生效。两套配置复用同一 seed 1003 的固定长度请求。

| 负载 | 吞吐，CUDA GDN → Triton GDN（token/s） | 变化 | 平均延迟（ms） |
| --- | ---: | ---: | ---: |
| 8,192→1，C8 | 34,093.78 → 33,553.16 输入 | −1.59% | TTFT 1,858.73 → 1,888.62 |
| 8,192→1,024，C47 | 1,772.77 → 1,712.95 输出 | −3.37% | TPOT 24.75 → 25.57 |

两档均通过实际长度、缓存增量和延迟阈值核验。结果来自跨时段同种子筛选，两档吞吐及延迟均回退，后续保留 CUDA GDN。Triton MoE 与本轮是独立变量，下一轮用之前确认的 Triton MoE 容器搜索解码上限。

- [同请求对照 JSON](mean-sla-gdn-triton-comparison.json) SHA256 `1f828002c2a077d568f6080b381d4c7037a788acdd6eda5d594a749a69bf8ddf`。
- GDN 路径筛选 `runs/mean-sla-gdn-triton-screen-20261207T211804Z-zZgYRg`。
- Triton MoE 解码并发搜索 `runs/mean-sla-moe-triton-frontier-20261207T214952Z-GsdLlJ`，进程 1671536。

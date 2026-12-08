# Qwen4 Triton MoE C64 纯解码画像

在单卡 Triton MoE、MTP3、16,384 批 token 配方上，发送 64 条固定 8,192→1,024 请求。首 token 计数器达到 64，且 64 条仍在运行后启动 PyTorch profiler。按配置延迟 8 次迭代并最多采 32 次。64/64 请求的实际长度一致，前缀缓存新增命中为零。

| 内核 | 发射次数 | 累计内核耗时（ms） | 占全部内核耗时 |
| --- | ---: | ---: | ---: |
| Triton fused_moe_kernel | 2,752 | 498.12 | 33.07% |
| CUDA GDN decode/MTP | 960 | 438.40 | 29.11% |
| CAKE QSA NVFP4 | 416 | 61.97 | 4.11% |
| HC combine-and-normalize | 2,816 | 19.11 | 1.27% |

两个热点合计占累计内核耗时 62.18%。MoE 最常见的两个网格为 2,944 和 5,888 个 block，每个 block 128 线程，各发射 1,312 次。GDN 最常见网格为 64×32×1，每个 block 256 线程。HC combine-and-normalize 在这个窗口的占比为 1.27%。

记录包含 53,440 个 kernel 事件，其中 51,616 个带 CUDA Graph ID。内核耗时之和为 1,506.10 ms，首末内核时间窗为 1,421.91 ms，时间区间并集为 1,411.23 ms。画像用于选择下一轮内核候选。正式吞吐与 TPOT 仍来自无画像复验。

- [内核汇总 JSON](mean-sla-moe-triton-decode-profile.json)。
- Trace SHA256 79b25a53721deb9fc33cd310827d72b9e0a566f027763c39bc03e6beda7f3914，原始记录 runs/mean-sla-moe-triton-profile-20261207T225933Z-JallrE。
- [C64 三种子复验](mean-sla-moe-triton-limit.md)。

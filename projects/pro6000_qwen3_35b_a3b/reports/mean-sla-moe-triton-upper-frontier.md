# Qwen4 单卡 Triton MoE 解码并发上界扩展

固定 8,192→1,024 token、seed 1001、MTP3、16,384 批 token。单张 RTX PRO 6000 SE 复用了上一轮候选容器并独立重启。逐条复算 3,350 次正式请求的长度、错误状态、平均 TPOT、吞吐和各测点缓存命中增量。每点请求数为并发的 10 倍，平均 TPOT 门限为 30 ms。

| 并发 | 精确完成 | 输出吞吐（token/s） | 平均 TPOT（ms） | 门限 |
| ---: | ---: | ---: | ---: | --- |
| 64 | 640 | 2,073.96 | 28.85 | 达标 |
| 65 | 650 | 2,059.54 | 29.53 | 达标 |
| 66 | 660 | 2,025.20 | 30.58 | 超限 |
| 68 | 680 | 2,085.61 | 30.61 | 超限 |
| 72 | 720 | 2,128.04 | 31.76 | 超限 |

单轮最高达标吞吐出现在 C64，为 2,073.96 token/s，平均 TPOT 28.85 ms，请求级 TPOT P95 为 43.92 ms。最高达标测点为 C65。按二分筛选路径，C67 留待其他测量。

C64 两次独立启动使用相同 seed，输出吞吐为 2,062.30 和 2,073.96 token/s，平均 TPOT 为 28.99 和 28.85 ms。三个新 seed 的独立复验已入队，记录每次门限结果。

独立复验 seed 1008 的 C64 达到 2,078.61 token/s，平均 TPOT 28.73 ms。C65 达到 2,059.20 token/s，平均 TPOT 29.61 ms。

Seed 1009 先测 C65，输出吞吐为 2,025.21 token/s，平均 TPOT 30.10 ms 超过门限。随后 C64 达到 2,065.71 token/s，平均 TPOT 28.98 ms。三组复验已完成，C64 三次达标，C65 两次达标。见 [三种子独立复验](mean-sla-moe-triton-limit.md)。

固定镜像的 FULL 均匀解码图覆盖 C64 和 C68，运行时分派可能把中间的请求数填充至 68。下一项筛选显式补入 C65、C66、C67，以相同 seed 配对测 C66 与 C67。配对脚本将核对启动时生效的图列表和实际请求，保留原图点、镜像和设备配置。

CUDA Graph 配对的原图对照先测 seed 1011，C66 为 2,068.03 token/s、平均 TPOT 29.90 ms，达标余量 0.10 ms。660 条实际长度通过复算，缓存命中增量为零。首轮 seed 1001 在相同并发为 30.58 ms。C66 在两组 seed 的门限结论不同，新增图的效果由进行中的同种子配对判断。

同一 seed 的原图 C67 为 2,051.35 token/s、平均 TPOT 30.67 ms。候选首次启动后，校验脚本将 Docker 环境变量的排列差异判为配置差异。复核确认变量名和值一致，且引擎初始化记录确实增加了 C65、C66、C67 三档。修正后沿用两档已经验算的原图结果并完成候选侧。两档候选均超过 30 ms，本轮保留原图。 [完整配对结果](mean-sla-decode-graph-grid.md)

- [上界扩展 JSON](mean-sla-moe-triton-upper-frontier.json) SHA256 59a978947d6a6576127d436ed121395aa4d52536f8e8349830514973916a6e75。
- [首轮并发结果](mean-sla-moe-triton-frontier.md)。
- [首批与后续请求延迟诊断](mean-sla-decode-request-latency.md)。
- 原始证据 runs/mean-sla-moe-triton-upper-frontier-20261207T221900Z-dlW9dW。
- 独立复验脚本 `configs/check-mean-sla-moe-triton-limit.sh`，日志 `runs/mean-sla-moe-triton-limit-job.log`。

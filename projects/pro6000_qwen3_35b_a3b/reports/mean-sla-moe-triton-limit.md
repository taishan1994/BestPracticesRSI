# Qwen4 单卡 Triton MoE C64 和 C65 独立复验

单张 RTX PRO 6000 SE，TP1、FP8、NVFP4 KV、MTP3、16,384 批 token。每个 seed 独立重启并通过冒烟。固定 8,192 输入和 1,024 输出 token，正式请求数 N=10C，平均 TPOT 门限为 30 ms。Seed 1009 反向运行两个并发点。6 个测点的 3,870 条请求逐条复算，前缀缓存新增命中为零。

| Seed | 并发 | 正式请求 | 输出吞吐（token/s） | 平均 TPOT（ms） | 门限 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1008 | 64 | 640 | 2,078.61 | 28.73 | 达标 |
| 1008 | 65 | 650 | 2,059.20 | 29.61 | 达标 |
| 1009 | 64 | 640 | 2,065.71 | 28.98 | 达标 |
| 1009 | 65 | 650 | 2,025.21 | 30.10 | 超限 |
| 1010 | 64 | 640 | 2,054.45 | 29.22 | 达标 |
| 1010 | 65 | 650 | 2,059.67 | 29.58 | 达标 |

| 并发 | 达标组数 | 三次吞吐均值（token/s） | 三次平均 TPOT 均值（ms） | 单轮最高平均 TPOT（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 3/3 | 2,066.25 | 28.98 | 29.22 |
| 65 | 2/3 | 2,048.02 | 29.76 | 30.10 |

C64 是三次均达标的测点中吞吐均值最高的一档。最小达标余量为 0.78 ms。该结论适用于本机设定的固定长度、平均延迟门限和实测并发点。

Auto MoE 同一负载在 C58 独立三次达标。两套后端在相同并发上的收益，以及 C8 prefill 的吞吐变化，见 [C8 和 C47 的三对独立复验](mean-sla-moe-triton-verification.md)。[Auto C58 复验](mean-sla-bt16k-limit.md)。

- [独立复验 JSON](mean-sla-moe-triton-limit.json) SHA256 a5e0e86ffe0fb86dce06ea26b7b4c206947000834984e6dfaf1adcf692f020a0。
- 原始记录 runs/mean-sla-moe-triton-limit-20261207T224727Z-KmDDXE。
- [上界筛选](mean-sla-moe-triton-upper-frontier.md)和[首批与后续请求诊断](mean-sla-decode-request-latency.md)。

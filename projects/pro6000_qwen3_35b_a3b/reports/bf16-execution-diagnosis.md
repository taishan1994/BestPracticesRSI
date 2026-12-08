# Qwen4 BF16 单卡执行路径

对当前 BF16 GDN、Triton MoE、MTP3 配方采集三段时间线。Prefill C8 单独发一波请求，Decode C73 的混合阶段和稳态阶段从同一波请求分段采集。画像用于定位开销，资源占用、吞吐和 SLA 以无 profiler 的正式测试为准。

## 已有时间线的复算

下表来自历史的 Auto MoE Prefill 与 Triton MoE FP32 GDN Decode。时间按区间并集计算，同一时刻只计一次。GPU 空隙指捕获范围内没有 kernel、memcpy 或 memset 的区间，可结合执行标注与主机同步判断来源。

| 历史窗口 | GPU 时间跨度 | GPU 空隙 | 显式搬运 | 搬运与 kernel 重叠 | 可辨认的集合通信 kernel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill C8 | 2,014.69 ms | 72.90 ms | 2.97 ms | 0.006 ms | 0 |
| 稳态 Decode C64 | 1,421.91 ms | 9.70 ms | 1.03 ms | 0.056 ms | 0 |

历史 Decode 窗口的 32 步均只有解码请求，每步调度 256 token。这两段时间线的显式整块搬运时间均低于窗口的 0.15%。TP1 画像未观察到多卡集合通信。MoE 与 GDN kernel 自己的 DRAM 读取仍需单独测量。

## 算子计算与访存

在历史 Triton FP8 MoE 微基准中，每个上投影或下投影处理 256 token、top-k 8，即 2,048 个有效路由行。均匀路由时上、下投影的有用计算吞吐分别为 23.46、22.36 TFLOP/s，有偏路由为 42.46、72.79 TFLOP/s。计算按投影实际尺寸取 `2 × 有效路由行 × K × N / 时间`，填充行不计入有效 FLOP。均匀路由中上、下投影实际填充到 4,128 与 4,112 行，约为有效路由行的两倍。该结果支持测实际路由分配与填充，再选择如何减少空 tile。 [既有 MoE 微基准](moe-fp8-tile-result.md)

当前账号用 Nsight Compute 查询 GPU 0 的 DRAM 与 tensor 指标，驱动返回 `ERR_NVGPUCTRPERM`。硬件计数器的实际 DRAM 吞吐和 MBU 尚无读数。NVIDIA 对该 Server Edition 标注 1,597 GB/s 峰值显存带宽。 [NVIDIA 规格](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/)

本轮新画像原始目录为 `runs/mean-sla-gdn-bf16-profile-20261208T063828Z-UfrTOg`。

## 当前 BF16 混合调度

C73 混合窗口的 16 步同时调度 2–3 个 Prefill 请求与 34–62 个 Decode 请求，每步合计 15,288–15,480 token。GPU 活动跨度 8,058.22 ms，其中 kernel 并集 8,038.16 ms，显式 memcpy/memset 并集 12.16 ms，有 0.034 ms 与 kernel 重叠。该窗口的显式搬运约占 0.15%，可观察 GPU 空隙约占 0.10%。热点包括 Triton fused MoE（15.93%）、两类 SM120 GEMM（合计 24.13%）、CAKE QSA（11.50%）。核占比以 kernel 持续时间之和为分母。 [本轮画像 JSON](bf16-execution-diagnosis.json)

同配置的 Prefill C8 独立窗口有 8 条请求全部满足长度校验，前缀缓存新增命中为零。尝试采集纯 Decode 时，首 token 计数器在画像脚本的 20 秒等待窗口内未达到 73 个活跃请求对应的目标，纯 Decode 窗口未生成。混合窗口只用于分析捕获到的实际步形状，正式 SLA 仍由无画像的单轮测试判定。

已启动一个调度源码候选。仅在运行队列已有 Decode 且存在 Prefill 工作时，将每步 token 上限从 16,384 限至 8,192，其他步骤沿用原调度。它检验缩短混合步能否降低 Decode TPOT，并同时记录 Prefill TTFT。候选用同一容器镜像、GPU、种子 1021、C8 Prefill 和 C73 Decode，两项各测一次。首个容器创建后，Docker 将默认关闭的 `OomKillDisable` 序列化为 `false`，触发了对照校验，尚未启动测试。校验统一了这两种默认值，当前实验目录为 `runs/gdn-bf16-upper-frontier-20261208T065032Z-TVcXQ2`。

## Triton MoE 工作分派

已为 GPU 0 排队一个算子实验。原 launcher 按专家分配数组的容量发射 CTA，多余 CTA 读到运行时行数后退出。候选用固定数量的 CTA，每个 CTA 按网格跨度循环处理实际存在的 tile，GPU 端读取有效网格，无需主机读取路由结果。保持 FP8 计算、专家内行填充和写回规则，使用同一路由和权重做 CUDA Graph 对比，并校验 BF16 输出。测试覆盖上下投影与两种路由，比较每个 SM 对应 2 或 4 个 CTA 的发射网格。Pinned 源码提取和调用签名已通过 CPU 预检，算子计时等待调度候选释放 GPU 0。

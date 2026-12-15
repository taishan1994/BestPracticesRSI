# C001 官方基线后的瓶颈诊断：小shape grouped GEMM优先

## 运行与协议

- 项目 `projects/claude_kimi31pro_GLM-5.3-Fused-MoE`，候选 C001（`glm52_moe_c001`，cuBLAS grouped BF16）。冻结 `moe_cuda.cu` SHA-256 `6f264f70e031495c3b289f7d207ec410eb3505c2269a2efb6a50d81dfccab8b2`。
- 官方 correctness 与独立 audit 在 `official-pipeline/` 已实际完成：54个 shape×seed×stress 组合通过，独立9项通过。此次 `benchmark-resume` 的源哈希与旧通过门禁完全一致，只执行原始 `benchmark.py`，不是重新执行54组 correctness。
- 物理 GPU6，mask UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`；nsys报告设备RTX PRO 6000 Blackwell，188 SM。此profile未锁频；开始/结束观测SM 2280 MHz、memory 12481 MHz，clock event `0x400`。这些频率不能转成官方同频A/B确认。
- 官方几何平均 **0.0908**，严格超过0.1440和强目标0.1500均未达到；原始`RESULT: OK`只是0.01的脚本门槛。
- 诊断profile使用T=1/512，seed42，模型初始化T=512；每shape相等10 warmup，再每shape3次forward、128MiB L2 flush与每调用同步。Nsight capture range排除初始化和warmup；`forward_T`由NVTX标记。profile结果不计官方分数，不能因其观测开销改写官方median。

## 官方端到端基线

| 官方shape索引 | T | CUDA-event median (ms) | TFLOP/s | 显示fraction |
| --- | ---: | ---: | ---: | ---: |
| 0 | 4096 | 10.941408 | 169.578 | 0.3392 |
| 1 | 4127 | 10.966272 | 170.474 | 0.3409 |
| 2 | 1 | 0.426432 | 1.062 | 0.0021 |
| 3 | 8192 | 16.511808 | 224.739 | 0.4495 |
| 4 | 512 | 8.920160 | 26.000 | 0.0520 |
| 5 | 1000 | 9.265856 | 48.888 | 0.0978 |

分数来源：`benchmark-resume/benchmark.log`的最终`peak_fraction: 0.0908`。显示TFLOP/s除以500后的几何平均为0.0908234，与官方四位显示一致；不能拿独立舍入后的fraction重算并覆盖官方全精度结果。原pipeline舍入误判保留在`result.json`，只读复核保存在`parsed-measurement.json`。

## 瓶颈证据与五向分析

三次profile的中位数（raw trace按外层`profile_T...iteration...`归并，包含无forward NVTX前缀的memory op）：

| T | forward GPU span (ms) | GPU activity (ms) | 两次grouped GEMM (ms) | 时间线其余非busy间隙 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.463272 | 0.387495 | 0.370887 | 0.075777 |
| 512 | 8.938085 | 8.900420 | 8.802370 | 0.037665 |

证据：`profile-t1-t512/timeline.nsys-rep`、`stats.txt`、`_cuda_gpu_trace_nvtx-name.csv`及自动归并的`breakdown.json`。`summarize.py`只读取trace，没有重复计时。GPU span不是官方CUDA-event时间；该区间的非busy时间同时包含profile/launch影响，不能精确等同于原始host overhead。

| 方向 | 当前观测 | 竞争解释与边界 | 关键路径判断 |
| --- | --- | --- | --- |
| 调度 | 两次grouped GEMM均以grid 188、block 128出现在trace。T=1三次gate GEMM约0.2629–0.2649ms，down约0.1065–0.1080ms；T=512 gate约5.841–5.867ms，down约2.945–2.952ms。 | C001给小M专家的tile/scheduling可能不适合188 SM上的权重访问；grid尺寸不等于占用率，未采内部counter。 | 是，最高优先级。 |
| 计算 | BF16实际参与真实9T个expert-token pair的GEMM，FP32累加；T=512两次GEMM约8.802ms，非GEMM自定义kernel约0.098ms。 | 小M下需要区分tensor-core tile padding、尾块和DRAM访问；不能从FLOPs公式推断实际芯片利用率。 | 是，通过小M tile/调度或专用CUDA C++ GEMM替换实验。 |
| 访存 | 所有非空专家的真实权重每个forward必须读取；T=512 gate与down GEMM占主导，gather约0.038ms、SiLU约0.030ms。T=1 down GEMM有效权重字节流量约151MB/0.106ms，明显高于gate约302MB/0.264ms。 | 这只是基于至少读一次权重的有效字节/时间，不是Nsight Compute实测DRAM带宽；重复读、sector效率和cache尚未测。 | 大概率是，需要后续NCU验证实际sector/occupancy。 |
| 通信 | 没有跨GPU通信。counts D2H仅1KiB，GPU memory op约0.4–1.2us；另有cuBLAS H2D tiny copies。 | D2H/同步与等待的exposed时间可见，但小copy字节数不能代表同步成本；仅移除它救不了T=512的8.8ms GEMM。 | T=1次要，T=512小项。 |
| 重叠 | trace中metadata/gather/GEMM/SiLU/down/combine均同一stream顺序执行，没有观察到kernel间重叠。 | 不增加旁路stream来规避依赖；group级别同流并发/occupancy需要NCU区分。 | 尚不是优先干预项。 |

## MFU/MBU口径

- 官方peak_fraction = `T×9×(4×4096×2048 + 2×2048×4096) / median_seconds / 1e12 / 500`六档几何平均；真实所有token/routed/shared pair均计算，没有把无效pair当工作量。
- 官方`gbps`是`bytes_formula/ms`，不是nsys实测DRAM带宽；T=512显示1451.053GB/s不能称为profiling验证的DRAM利用率。
- 上述按profile kernel duration计算的GEMM占比和权重字节/时间仅用于比较相位，不重建官方总分，不宣称topology/memory saturation。

## 优化假设、局部验证与淘汰标准

1. 最高优先级是小M grouped GEMM。若新的CUTLASS/自定义CUDA tile能显著缩短T=1两次GEMM，而数值保持正确，才值得进入six-shape确认；device descriptor优化只作为后续次要候选。
2. C002首个独立实现使用CUTLASS 128×128×32 grouped tensor-op与压缩非空专家列表；它仍保留counts D2H。T=1 nominal局部reference对比与生产`-O3`构建是下一步，静态编译/HMMA/寄存器数不能充当GPU性能。
3. 若C002小shape无改善或退化，下一候选优先更小M tile或真实小M专用kernel，而不是先将profile次要项当主优化。
4. 端到端确认必须保留原correctness、独立route/state audit，然后原始完整六shape benchmark。A/B要求相等warmup、AB/BA、至少三轮且各轮同一SM/memory实际频率；任一轮时钟变化或throttle为inconclusive。
5. 只有官方几何平均严格大于0.1440才能报告超过公开目标；即便达到0.1440也要说明强余量0.1500是否达到。

## 当前决策

- C001保留为**未达标官方基线**，不是最终最优实现。
- profile已反驳“先优化gather/SiLU或单独去除counts同步就能解决总目标”的优先级：二者不能覆盖主要8.8ms。
- C002尚在进行局部GPU验证；没有候选性能或全shape正确性结论。

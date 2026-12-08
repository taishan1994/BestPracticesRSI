# Qwen4 单卡固定长度 CPU/GPU 画像

已确认的 MTP3 / 16,384 批 token 配方保持不变。独立画像服务用 PyTorch profiler 采集 CPU 与 CUDA 事件。C8 prefill 完成 8/8 条 8,192→1 请求，C47 混合解码完成 47/47 条 8,192→1,024 请求，实际长度精确，前缀缓存命中增量为零。画像记录用于诊断，SLA 继续使用无画像的正式试验。

| Trace | 主要内核 | 内核累计耗时占比 |
| --- | --- | ---: |
| C8 prefill | 两类 SM120 DeepGEMM | 13.61% |
| C8 prefill | CAKE QSA NVFP4 | 12.45% |
| C8 prefill | HC combine/norm、gate/mix | 16.97% |
| C47 混合解码 | 两类 SM120 DeepGEMM | 34.69% |
| C47 混合解码 | GDN decode MTP | 20.09% |
| C47 混合解码 | CAKE QSA NVFP4 | 3.68% |

占比使用同一 trace 内各 CUDA kernel 事件的持续时间之和。并发流可能重叠，C47 的 1,571.07 ms 累计 kernel 耗时对应首末 kernel 时间窗约 1,480.75 ms。短窗口的热点用于选候选，回到同负载正式测量检验吞吐和延迟。

`benchmarks/summarize-profile-trace.py` 从 Kineto 记录复算耗时、发射次数、网格形状和各设备的 kernel 时间区间并集。C8 有 8,310 次 kernel 发射，区间并集 1,938.83 ms。C47 有 59,159 次，区间并集 1,475.54 ms，其中 54,763 次带 CUDA Graph ID。两个基准的分析 JSON 保存在原始画像目录。

运行日志显示基准路由专家使用 `TritonOrDeepGemmExperts`，实际采样包含 SM120 FP8/FP4 DeepGEMM 内核。下一轮在 MTP3 / 16,384 下加 `--moe-backend triton`，测试显式 Triton 路径。候选先核对后端、运行时冒烟与请求正确性，再比较 C8 和 C47。

### HC combine-and-normalize 算子筛选

Prefill trace 中，`_hc_combine_norm_kernel` 在实际 8,192 和 16,384 行形状分别发射 32,768 和 65,536 个 block。每个 block 用 128 线程。候选仅让这两个大形状采用 8 warps，较小形状保留 4 warps。合成输入覆盖两档大形状和 64 行对照，分别检查有无门控共享专家。先核对 BF16 输出，再交错计时。算子测试用于筛选可复验的端到端候选。

六组 BF16 输出通过逐元素校验，四个大形状的中位算子耗时增加 0.17%–0.65%。服务保留原始 launch 参数，下一轮测残差读取的缓存逐出优先级。见 [算子筛选结果](hc-combine-warps8.md)。

- 画像目录 `runs/mean-sla-bt16k-profile-20261207T203154Z-GMU8e3`，原始 trace 保存在服务器。
- Prefill trace SHA256 `7f4c787f72bcb76e4084d4915e90f4421b4333cd409631be6ded882256425eba`。
- 混合解码 trace SHA256 `0bbfbea148e10aea698f19e6e19d6ff74a82eaba8401ea505884b13354f62e8d`。
- Triton 对照目录 `runs/mean-sla-moe-triton-screen-20261207T204933Z-udT5OG`，进程 1628217。

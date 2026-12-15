# C002 性能计数器尝试：没有取得 counters

## 实际结果

目标是解释 C002 T=512 两次 grouped GEMM 实际访存和 occupancy，使用物理 GPU6 UUID mask，candidate 源为已通过 local nominal 的 RowMajor 版本，沿用已构建扩展，预热 10、profiled forward 1、逐调用 L2 flush。Nsight Compute 显式 `--clock-control none`，没有主动锁频或修改 NVML 时钟。

1. `ncu-t512/` 首次使用 `--kernel-name regex:cutlass`。实际 Python/profile 完成，profile 前后 SM 2280/2272 MHz、memory 12481 MHz，持续 Reliability `0x400`；日志明确 `No kernels were profiled`，没有 `.ncu-rep` 或指标。不能把完成的 Python 执行当作一次 kernel counter 采集。
2. `ncu-t512-kernel-selector/` 根据日志提示改用实际 `Kernel` 名称。此次在 profile 开始时遇到 `ERR_NVGPUCTRPERM`，NVIDIA GPU Performance Counters 没有权限。没有请求提权、修改驱动参数或绕过硬件计数器权限，也没有成功指标可供后续解释。

## 五向结论边界

| 方向 | 可用观测 | 不能推断的内容 |
| --- | --- | --- |
| 调度 | C002 T=1/512/1000 local nominal 通过；与 C003 的同频配对已有真实数据。 | 没有 NCU warp occupancy、waves/grid 内部 counter，不能把模板占用推断当成实测。 |
| 计算 | 完整 GEMM 输入/输出仍在执行；tile 候选单独验证。 | 无法用没有采集的指令 counter 证明 Tensor Core 利用率。 |
| 访存 | 原始物理布局可按本地 CUTLASS 索引定义分析；现有 nsys 只知 kernel 持续时间。 | 无法报告实测 DRAM read/write bytes、sector efficiency 或 DRAM saturation。 |
| 通信 | counts D2H 与 host descriptors 仍在实际实现中。 | 不依据 profiler 失败宣布 device descriptors 有性能收益。 |
| 重叠 | 同 stream 依赖和 timing gate 保持不变。 | profiler 是否开启都不是官方 score，不借 replay 影响正式计时。 |

## 决策与保留证据

保留两次原始 `ncu.log`，第一次还保留成功完成的 `profile.json/profile.log` 作为边界。没有生成虚构 metrics 或 MFU/MBU。后续预打包权重 C004 是独立的、需要真实 reference 与同频配对证明/反驳的物理布局假设，不是“counter 已经证明有效”的方案。

现有 C001 nsys 小 shape 结果仍然可用，官方六档最佳仍只有 C001 0.0908；硬件完整验收仍未完成。

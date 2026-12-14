# 测量协议 v1（R0 起冻结）

## 计分和正确性

- 评分程序来自 `Infatoshi/kernelbench.com` 的 `benchmarks/cuda`。本项目使用
  `problems-rtxpro6000/01_glm52_fused_moe`；不采用榜单上任何模型的 trace、源码或中间 trace。
- 指标为 `geomean(T4096,T4127,T1,T8192,T512,T1000)` 的 `achieved_tflops / 500 TFLOPS`。
  每 shape 15 次 CUDA event 计时取中位数，10 次 warmup，计时之间由原版 harness 写 128 MiB L2。
- `check.py` 必须在原版 `problem.yaml`、全部六 shape、3 个 seed 和数值压力例上打印 `PASS`。
- 候选只安装 `solution.py` 及自己新增的 CUDA 源。冻结的 reference/check/benchmark/shapes/yaml
  文件不修改。`run_candidate.py` 安装候选字节副本及 SHA-256 manifest，让原版 check.py 的语言
  门禁与导入读取同一版本；拒绝覆盖手工编辑的文件。快速诊断工具不是晋升依据。
- T=1 既要满足数值，还要覆盖 routing / SwiGLU / scatter 的实际执行，不能靠直接跳过路由。
  任何按 T 分派的实现均在同 shape 上做正确性检查；不能读取 caller/文件名来选择实现。

## 频率一致性

- 独占目标：宿主机索引 **6**，UUID **GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36**。
  非特权容器以该 UUID 映射，CUDA 进程内只使用 `cuda:0`。
- **禁止再使用 `--privileged` 容器 `nvidia-smi -i 0`**：此平台 privileged 模式可见全部
  宿主机 GPU，该索引指向外国服务占用的 GPU。其它卡不锁频、不重置、不计时。
- 当前账号不能直接 UUID 锁频，`sudo` 也返回 not in sudoers。时钟锁定未实施过。
  需要管理员协助时只针对该 UUID，并核对运行前后所有卡状态，绝不使用特权容器碰其它 GPU。
- 不把自己无法修改的频率说成锁定。配对比较以两端实测为准：只有 A 与 B 前后 NVML
  SM/MEM 四项全部相同才接受。期望稳态为 SM=2422/MEM=12481；实际若同处另一相同档
  （例如小形状观察到 2272/12481）可以进入该档配对，但需报告每对原始频率、绝对延迟和倍率。
  单臂门允许的不同频率、不同 seed/shape 或任何时钟变化一律丢弃并记录，不按读数挑选最优一方。
- 候选/对照在同一个脚本进程或独立进程交替 A/B，相同 seed、缓存冲刷、warmup 和重复次数；
  记录绝对 ms 与倍率。标为“同自然频率”的结果不能描述为“锁频”。

## 结果分层

- 开发筛选可用精简重复；最终结果为完整六 shape，至少 3 组独立重复，报告 geomean 区间。
- 官方榜单是外部参考，不在本机自动声称完全等价；领先判定必须给出本机冻结评分程序的
  `peak_fraction`，并标注官方正式复测尚未发生。不得以局部 GEMM 倍率代替完整 forward 的计分。

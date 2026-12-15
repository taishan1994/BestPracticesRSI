# 固定评测协议

所有文件来自 [KernelBench-CUDA master](https://github.com/Infatoshi/kernelbench.com/tree/master/benchmarks/cuda)，源文件列表与 SHA-256 见 `upstream-manifest.json`。榜单网页名是 GLM-5.3 Fused MoE，内部冻结题目为 `01_glm52_fused_moe`。只取题面、正确性验证、评分程序和公开汇总分，不读取任何参赛模型 trace、源码或详细解题日志。

- 单卡 `RTX_PRO_6000`，BF16，`E=256`、`top_k=8`、`n_shared=1`、`H=4096`、`I=2048`。
- 计算：一个 shared expert 无条件作用于每个 token；每个 routed id 权重只作用于对应 token–expert 对。输出 BEFORE 精度为 FP32 oracle 再转 BF16。
- T 依次为 4096、4127、1、8192、512、1000。不允许只覆盖小 T 或计时采用不同入口绕过 correctness。
- `check.py` 原始固定版本，三个 seed 乘每个 stress case 的全部六个 shape 必须 PASS。
- `benchmark.py` 原始固定版本，10 次预热，每 shape 15 次有效计时，L2 flush，CUDA event median。TFLOP/s 分母是官方 500 dense BF16 TF/s，分数为六个 `solution_peak_fraction` 的几何平均。
- 公开榜首分是 0.1440，必须严格大于，目标留一定余量达 0.1500；本地 score 还没有超过时没有完成目标。

## 频率与环境

- 以 GPU UUID 固定实际 GPU 6；禁止用可见 CUDA ordinal 6 再次选择其他卡。主要 CUDA 进程以 `CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36` 运行。此设备由用户在 2026-12-13 明确指定，原 GPU5 记录不再用于候选实验。
- 目标 SM 2415 MHz、memory 12481 MHz。本人的 shell 即使 uid=0 也无 NVML 时钟管理权限；nvidia-smi 和 NVML 均报 NoPermission。这一限制会保存为原始日志。
- 噪声较小的 screening 保留实际采样；候选晋级或淘汰结论以相同实际 SM 档、相同热身及 A/B 配对为准，至少三轮。采样发现不同频率或新降频事件时该轮标 inconclusive，不用它证明收益。
- 不改官方计时文件来获得分数，不在计时中跳过计算、权重、写回或隐藏异步工作。

## 上界

先实现通用 grouped BF16 GEMM，后续候选只在逐 shape 数值无误、消耗所有真实路由、完整矩阵验证和相同协议计时后才可晋级。可用 cuBLAS 分组内核作对照，不得将其等同于榜单已经验证的 fused MoE 成绩。

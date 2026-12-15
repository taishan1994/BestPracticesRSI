# R038：单 expert fused dequant + BF16 MMA 原型

## 背景与范围

R037 已通过 H1–H4：3-bit bit-plane 打包可由 CUDA 逐位复现 R030 `residual_bits=3`，W1 packed 读取 1487.95 GB/s、mixed 反量化 1498.89 GB/s、反量化 ALU 开销 1.00052；5/5 轮 clock 一致。1.284047 B/weight 的字节前提成立。

本 run 只回答一个 native 问题：把 3-bit 反量化放进 GEMM 主循环、经 SMEM 喂 BF16 tensor core 后，单 expert W1 的 correctness 与 TF/s 是否仍可能支撑官方几何平均 0.1440。不做路由、不做 W2、不做 SiLU、不做 grouped、不产生候选或官方分数。

## 显式假设

**H5（correctness）**：单 expert W1 GEMM `Y[M,N] = X[M,K] @ W1^T`，X BF16、W1 按 R037 布局打包，输出 BF16；与 R030 反量化后的 BF16 权重做 GPU BF16 张量核 matmul 相比，`max_abs_diff` 在 FP32 累加顺序差范围内（相对误差 ≤2e-2，且无 NaN/Inf）。M∈{128,256,512,4096}。

**H6（吞吐）**：同一 128×128×32、warp 64×64×32、2-stage `MmaPipelined`，自定义 `PackedRb3IteratorB` 的耗时相对同 tile 的纯 BF16 `PredicatedTileIterator` 不超过 1.25×；按真实 T8192 的每 expert 平均 M≈256 计，fused 反量化吞吐 ≥300 TF/s 才有机会触及官方 0.1440。若原型明显低于该值，停止，不进入 W2/grouped/SiLU，不建 C011。

## 方法与门禁

- 复用 R030/R036/R037 冻结 SHA；只读 reference `w1_routed[0]`，量化 residual_bits=3，按 R037 `pack_rb3` 打包。
- 反量化严格 `__fdiv_rn(s,6.0f)`、`__fadd_rn(__fmul_rn(hi,s),__fmul_rn(lo,rs))`、BF16 舍入；编译 `--fmad=false`。
- 仅物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单可见设备。
- 5 warmup + 15 measured、128 MiB L2 flush、median；前后 `(SM clock, memory clock)` 一致才计该轮。
- 输出拒绝覆盖；原始失败日志保留。
- 不 native memcheck、不完整 54、不 9 项 audit、不官方六 shape，故不得称候选或分数。

## 停止条件

若 H5 失败（bit 布局/坐标/掩码错误）先修正布局并复测；若 H5 通过但 H6 的 fused 吞吐低于纯 BF16 的 0.80 或低于 300 TF/s（M=256），停止该 1.284 B/weight fused 路线并记录原因，不产生候选。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

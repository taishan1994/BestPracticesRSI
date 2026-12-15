# R037 结论：W1 3-bit bit-plane packed 的 native 逐位与流式探针

## 摘要

H1–H4 全部通过（有效轮 5/5，前后 clock 均为 `[2422, 12481]`）：

- H4：bit-plane 反量化与 R030 `residual_bits=3` 逐位一致；边界码覆盖 -3..3、16 个零 block；真实 `w1_routed[0]` 的 `equal=True`、mismatches=0，packed 参考路径与 R030 直接路径也逐位一致。
- H1：整卡规模 W1 packed 读取 1487.95 GB/s（门限 1350）。
- H2：W1 完整 3-bit 反量化相对只读同一批字节的耗时比 1.00052（门限 1.30）。
- H3：W1 反量化与 W2 INT8-only 连续混合的有效带宽 1498.89 GB/s（门限 1350）。

因此 R036 的 1.284047 B/weight 表示具备进入 native fused GEMM 原型的字节与 ALU 前提。本 run 不含 GEMM、路由、激活或输出写。

## 方法回顾

- 布局：对每个最后 K 维 128 元素 block、每个输出行 m，`hi [K,M]` INT8（M 连续）、`scale [K/128,M]` FP32、残差 48 B 三个 16-byte bit plane；`code = b0 | b1<<1 | b2<<2`，`code>=4 ? code-8 : code`。
- 反量化：`rs=s/6`，`w'=hi*s + lo*rs`，BF16 舍入；显式 `__fdiv_rn`、`__fmul_rn`/`__fadd_rn`，编译 `--fmad=false`。
- 设备：仅物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`。
- 计时：5 warmup + 15 samples、128 MiB L2 flush、CUDA events、median；AB/BA 交错五轮；每轮前后 `(SM clock, mem clock)` 完全一致才计入。
- 冻结：R030 `a20d8950…cba4`、R036 `6d1777cd…aa38`、reference `5eb967d4…b0f9`。

## 有效轮数据

| 指标 | 中位有效带宽 GB/s |
|---|---:|
| W1 packed read | 1487.95 |
| W1 packed dequant | 1487.20 |
| W2 packed read | 1406.17 |
| W2 packed dequant | 1406.17 |
| mixed read | 1500.00 |
| mixed dequant | 1498.89 |

`w1_dequant_overhead_ratio=1.00052`。5 轮 `clock_matched` 全为 true。

## 失败版本与修复（原始日志保留）

- v1：`Expected at least two devices, cuda:0 and cpu` — CPU/GPU 张量比较未搬移；
- v2：`Expected all tensors to be on the same device … CUDA__equal` — packed 参考比较仍在 CPU；
- v3：修复设备搬移后完成，5/5 轮有效。

## 边界与下一步

本 run 只回答读取/反量化，不含 GEMM、路由、W2 计算、SiLU、grouped 调度、memcheck、完整 correctness、9 audit 或官方六档，因此不是候选或分数。通过后只允许进入单 expert fused dequant + BF16 MMA 原型（R038），并由 R038 的 H5/H6 决定是否继续。

## 产物

- 结果：`stream-probe-v3.json`；原始日志：`stream-probe-v1..v3.log`。
- driver SHA-256：`d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`
- CUDA 源 SHA-256：`04f7512a6437e0aff151098e05762e7bd58ed5ee00d2065064142ce70693fe7e`

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

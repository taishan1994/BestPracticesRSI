# R038 结论：单 expert fused rb3 dequant + BF16 MMA 原型

## 摘要

H5 通过且是逐位通过：自定义 `PackedRb3Iterator` 在 `MmaPipelined` 的 global→register→shared 路径中反量化 INT8 high + 3-bit bit-plane 残差，输出与同 tile 纯 BF16 `PredicatedTileIterator` 在 M∈{128,200,256,512,4096} 上全部 `torch.equal`（max_abs_diff 均为 0）。packed 路径与 R030 `residual_bits=3` 反量化也逐位一致。

H6 失败且差距很大：fused/plain 时间比 3.35–3.99×（门限 ≤1.25×），fused/plain 吞吐比仅 0.26 左右；M=256 时 fused 17.81 TF/s，远低于 300 TF/s 门限。按 `diagnosis-before.md` 的停止条件，停止该 1.284047 B/weight fused 路线；不进入 W2/grouped/SiLU，不建 C011，不产生候选、官方分数或 trajectory 点。

## 方法回顾

- 单 expert W1：`Y[M,N] = X[M,K] @ W1^T`，K=N=4096，X BF16。
- 权重取真实 reference `w1_routed[0]`，R030 `quantize_int8_int4_blocks(residual_bits=3)`，按 R037 `pack_rb3` 打包；scale `s/6`，`__fdiv_rn`、`__fmul_rn`/`__fadd_rn`、`--fmad=false`。
- CUTLASS 2.x `MmaPipelined`：128×128×32，warp 64×64×32，instruction 16×8×16，2 stages，smem 32768 B（fused 与 plain 相同）；A 用标准 `PredicatedTileIterator`，scale/残差按 (k_block, n) 直接索引。
- 布局关键点：B 为 CUTLASS ColumnMajor(K)，即内存偏移 `k + n*K` 存 `B[k,n]=W1[n,k]`；直接使用 expert `[N,K]` 行主序缓冲区（fused 的 INT8 high、plain 的 BF16 权重）即可，无需转置。`decode_access` 从 8 个连续 k 的 INT8 与 3 个 16-byte plane 逐位重建。
- 计时：5 warmup + 15 samples、每样本 128 MiB L2 flush、CUDA events、median；AB/BA 五轮；每轮前后 `(SM clock, mem clock)` 完全一致才计入。
- 仅物理 GPU6 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`。

## H5（correctness）：通过

| M | exact fused==plain | fused vs torch BF16 最大相对误差 | finite |
|---:|---|---:|---|
| 128 | True | 3.45e-3 | True |
| 200 | True | 3.62e-3 | True |
| 256 | True | 0 | True |
| 512 | True | 0 | True |
| 4096 | True | 0 | True |

`packed_reference_equal_r030=True`；量化诊断 `max_abs_roundtrip_error=7.40e-05`。说明 bit-plane 顺序、符号扩展、per-128 scale、mask/坐标、fragment 顺序与 SmemIteratorB 约定全部正确。

## H6（吞吐）：失败

有效轮 4/5（第 3 轮前后 SM clock 2392→2422 不一致，保留原始数据但不计入）。有效轮中 fused 与 plain 的中位数：

| M | fused ms | plain ms | 时间比 | fused TF/s | plain TF/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.4946 | 0.1239 | 3.99 | 8.7 | 34.7 |
| 256 | 0.4823 | 0.1244 | 3.88 | 17.8 | 69.1 |
| 512 | 0.4700 | 0.1239 | 3.79 | 36.6 | 138.7 |
| 4096 | 1.3937 | 0.4162 | 3.35 | 98.6 | 330.2 |

门限：时间比 ≤1.25×；M=256 fused ≥300 TF/s。实际最大时间比 3.99×，M=256 fused 17.81 TF/s，均未通过。

## 解释

- 小 M 的 fused 时间几乎不随 M 变化（~0.48 ms），说明瓶颈不是字节流（每 expert B 仅约 23.6 MB），而是逐元素反量化指令：每个 8 元素 access 需要 1 次 8-byte INT8 load、3 次 plane byte load、per-128 scale 与 `fdiv`，再对每个元素做 3-bit 拼码/符号扩展/INT→FP32/两次乘加/BF16 舍入。该代价约为普通 BF16 `ld.global` 的 7–10 倍，且每个 M-tile 的 CTA 都会重复解码同一 B 列。
- 大 M 时重复解码放大到 M/128 倍：M=4096 有 32 个 M-tile，每个 N 列的 CTA 各自解码 4096×128 个 B 元素，因此即使单次解码正确，整体仍只有 plain 的约 26% 吞吐。
- 结论不是 bit 布局错误（H5 已逐位证明），而是“在 register 填充路径上做反量化”的固定开销无法被 1.284 B/weight 的字节收益抵消。即便把解码优化数倍，M≈256 时距 300 TF/s 仍有约 17× 差距；按 R037/R038 预先登记的判定，该路线停止。

## 构建与原始失败保留

成功版本 v6。此前 5 次编译失败均保留原始日志：

1. v1：`KERNELBENCH_BUILD_DIR` 不存在导致 torch file baton `FileNotFoundError`；
2. v2：`GemmCoord problem_size(int(M), int(N), int(K));` most-vexing-parse；
3. v3：`MmaCore::SmemIteratorA/B` 是 `RegularTileAccessIterator`，无 `store()`；改用 `RegularTileIterator`；
4. v4：`kernel::Gemm::Params` 第 7 参要求 `Epilogue::OutputOp::Params`；
5. v5：access iterator 默认构造被删除，不能在构造函数体内赋值初始化，改为 mem-initializer list。

最终构建：`TORCH_CUDA_ARCH_LIST=12.0`，`-O3 -lineinfo --fmad=false -std=c++17`，CUTLASS 4.3.5。

## 冻结与产物

- driver SHA-256：`592da16588b0aa6a28b94260f3ac5ec61a9f8b691edb007bc0214271cb30ae69`
- CUDA 源 SHA-256：`68df17d8c1a09f54afce99bca8bd35770ca9188e6a6f402403a8f51e6a5afbac`
- R037 driver SHA-256：`d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`
- R030 driver SHA-256：`a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`
- reference SHA-256：`5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`
- 结果 JSON：`gemm-probe-v6.json`；原始日志：`gemm-probe-v1..v6.log`。

## 边界

本 run 只覆盖单 expert W1 原型的 correctness 与吞吐，未做路由、W2、SiLU、grouped 调度、native memcheck、完整 54、9 项 audit、官方六档。因此不得称候选或官方分数。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

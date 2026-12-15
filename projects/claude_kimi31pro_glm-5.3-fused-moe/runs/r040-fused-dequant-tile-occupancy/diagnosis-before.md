# R040 预登记：fused decode 的 tile/warp 占用率诊断

## 已有证据

- R038：同 tile（128×128×32，4 warps）fused/plain 3.35–3.99×，M=256 17.81 TF/s。
- R039（仅把每 access 的运行时 64 位除法改为 2 的幂移位）：H5 仍逐位通过；
  fused/plain 3.50–3.70×，M=256 19.06 TF/s；v2/v1 fused 时间比 0.924–0.934
  （H7 判定“除法不是主要瓶颈”）。
- 资源检查：该内核 `REG:252`，128 threads/CTA，32768 B dynamic smem。每 SM 只能
  驻留 2 个 CTA，即 8 warps/SM（约 12.5% warp 占用）。plain 内核同为 252 regs，
  但它的装载是向量化拷贝且计算受限；fused 的逐元素解码依赖链在 8 warps 下无法
  被隐藏。
- 另注：R038/R039 的 H6b“M=256 fused ≥300 TF/s”在单 expert 探针中不可达——
  同 tile 的 plain 在 M=256 只有 69.3 TF/s（64 个 CTA），300 TF/s 只有在 256 个
  expert 并发的 grouped 聚合层面才有意义。本轮的绝对门限改用 M=4096（1024 个
  CTA，接近满占用）的 fused TF/s，并在诊断中明确这一区分。

## 本轮变更

`int8_rb3_fused_gemm_probe_v3.cu/.py` 以编译期 `RB3_VARIANT` 提供四种 tile/warp：

| variant | Threadblock | Warp | warps/CTA | 累加器/线程 |
| ---: | --- | --- | ---: | ---: |
| 1 | 128×128×32 | 64×64×32 | 4 | 128 |
| 2 | 128×128×32 | 32×64×32 | 8 | 64 |
| 3 | 64×128×32 | 32×64×32 | 4 | 64 |
| 4 | 64×64×32 | 32×32×32 | 4 | 32 |

除 tile/warp 形状外，decode 算术、packed 布局、头字段、输入、种子、warmup/样本数、
128 MiB L2 flush、AB/BA 交错、clock 配对协议与 R039 相同。variant 1 即 R039 的
配置，用作控制；与 R039 的比较使用 `gemm-probe-v7.json`。

## 预登记假设与门禁

- H5（每 variant）：M∈{128,200,256,512,4096} 上 fused 与 plain 逐位相等。
  任一 variant 失败即停止该 variant，保留原始日志。
- H8a（延迟隐藏）：至少一个 variant 在 M∈{512,4096} 上的 fused/plain 时间比
  ≤ 1.50×（当前控制为 3.50×/2.92×）。
- H8b（绝对吞吐）：达成 H8a 的 variant 在 M=4096 的 fused ≥ 233 TF/s
  （控制 plain 311.4 TF/s 的 75%）。
- H8c（资源佐证）：记录每个 variant 的 ptxas REG/SHARED 与每 SM CTA 数；若新的
  高占用 variant 没有改善 fused/plain 比，则“占用率不足是主因”被反驳。

## 判定与后续

- H8a 与 H8b 同时通过：支持“寄存器占用/延迟隐藏不足”是 R038–R039 的主因，允许
  下一轮设计 grouped fused 原型（仍需重新预登记门限；不是候选）。
- H8a 或 H8b 失败，且高占用 variant 的 fused 时间没有实质下降：判定 register
  路径 fused 反量化在 CUTLASS 2.x 2-stage 结构下不可行，永久停止该路线，不再在
  此方向上做微调。
- 无论结果如何，本 run 只覆盖单 expert W1、K=N=4096、CUTLASS 2.x MmaPipelined，
  不含路由、W2、SiLU、grouped 调度、memcheck、完整 54、9 项 audit、独立构建或
  官方六档；不产生候选、官方分数或 trajectory 点。

## 固定条件

- 物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单可见设备。
- 冻结：R030 `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、
  R037 driver `d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`、
  reference `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。
- 每轮前后 `(SM clock, memory clock)` 完全一致才计入。

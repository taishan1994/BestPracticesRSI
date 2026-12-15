# R039 预登记：R038 fused decode 的寻址除法修正

## 背景

R038 在同一 CUTLASS MmaPipelined（128×128×32，2 stages）上测得 fused/plain 时间比
3.35–3.99×、M=256 仅 17.81 TF/s，并依据预登记 H6 停止 register 路径 fused 反量化。
停止后复查 R038 源码与 SASS 发现一个实现缺陷：`decode_access` 每次访问都执行

```cpp
int64_t const n = offset / K_;   // K_ 是运行时 int64 头字段
int64_t const k = offset - n * K_;
```

GPU 没有整数除法指令，运行时 64 位除法被编译成一条长指令序列；每个线程在每个
K-tile 的 4 个 access 上重复，K=4096/32=128 个 tile，即每线程约 512 次运行时除法。
SASS 中 fused kernel 静态指令数 3704，而 plain kernel 为 1728，且出现成组的
IMAD.HI/UIADD3 序列，与除法展开一致。这是实现缺陷，不足以单独证明 1.284047
B/weight 的 register 路径 fused 反量化不可行。

## 本轮唯一变更

- 新增 `int8_rb3_fused_gemm_probe_v2.cu/.py`；R038 的 v1 源保持冻结不动。
- 只把 `(k, n)` 恢复从运行时除法改为 2 的幂移位/掩码：
  `n = offset >> log2(K)`，`k = offset & (K-1)`，log2K 在 iterator 构造时由
  `__clzll` 计算；`kb`/`lane` 的常量除法也写成移位。
- 反量化算术、`--fmad=false`、packed 布局、头字段、tile 配置、输入、种子、
  warmup/样本数、128 MiB L2 flush、AB/BA 五轮、clock 配对协议全部与 R038 相同。

## 预登记假设与门禁

- H5（正确性）：M∈{128,200,256,512,4096} 上 fused 与 plain 逐位相等，
  packed 参考与 R030 逐位一致。失败即停止本方案，保留原始日志。
- H6（性能，沿用 R038 门限）：
  - H6a：最大 fused/plain 时间比 ≤ 1.25×；
  - H6b：M=256 fused ≥ 300 TF/s。
- H7（本轮新增诊断）：在相同协议下比较 v2 与 v1 的 M=256 fused 中位时间。
  - v2/v1 ≤ 0.60：确认运行时除法是 R038 的主要成本，R038 的停止结论需要重新评估；
  - 0.60 < v2/v1 < 0.90：除法有贡献但还有其他主要成本；
  - v2/v1 ≥ 0.90：除法不是主要瓶颈，维持 R038 停止结论。

## 判定与后续

- 若 H5 失败：停止，不进入任何后续阶段。
- 若 H6a/H6b 仍失败且 H7 ≥0.90：维持 R038 的停止决定，register 路径 fused
  反量化不进入 W2/grouped/SiLU，不建 C011。
- 若 H6a/H6b 通过或被明显改善：允许下一轮设计独立的 grouped/W2 原型；仍必须
  重新预登记门限，且本 run 不产生候选、官方分数或 trajectory 点。
- 无论结果如何，本 run 只覆盖单 expert W1、K=N=4096、单一 tile 配置，不含路由、
  W2、SiLU、grouped 调度、native memcheck、完整 54 实跑、9 项 audit、独立构建、
  频率匹配诊断或官方六档。

## 固定条件

- 物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单可见设备。
- 冻结：R030 `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、
  R037 driver `d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`、
  reference `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。
- 每轮前后 `(SM clock, memory clock)` 完全一致才计入；不匹配轮保留原始数据但不用于
  诊断。

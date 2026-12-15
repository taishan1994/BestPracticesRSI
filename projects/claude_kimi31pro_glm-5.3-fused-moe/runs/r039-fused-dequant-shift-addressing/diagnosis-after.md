# R039 结论：移位寻址修正后 fused decode 仍为指令吞吐受限

## 摘要

H5 通过（逐位）。H6 仍失败：fused/plain 时间比 3.50–3.70×，M=256 fused
19.06 TF/s。H7 判定 v2/v1 = 0.924–0.934（≥0.90），即运行时 64 位除法不是主要
瓶颈；按预登记维持 R038 的停止结论。随后 `cuobjdump -res-usage` 显示该内核
`REG:252`、128 threads/CTA、32768 B smem，每 SM 只能驻留 2 个 CTA（8 warps，
约 12.5% warp 占用），由此把“占用率不足、解码延迟无法隐藏”列为本轮之后要检验
的候选主因（R040）。

## 方法

- 唯一变更：`(k, n)` 恢复由运行时 `offset / K_` 改为 `offset >> log2K` 与
  `offset & (K-1)`；`kb`/`lane` 的常量除法写成移位。算术、精度操作
  （`__fdiv_rn`/`__fmul_rn`/`__fadd_rn`、`--fmad=false`）、packed 布局、头字段、
  tile 配置、输入、种子、warmup/样本、128 MiB L2 flush、AB/BA 五轮与 clock
  配对协议与 R038 相同。
- 控制：R038 `gemm-probe-v6.json`（v1 源，SHA
  `68df17d8c1a09f54afcee99bca8bd35770ca9188e6a6f402403a8f51e6a5afbac`）。
- 本 run 仅物理 GPU6；不产生候选、官方分数或 trajectory 点。

## H5：通过

M∈{128,200,256,512,4096} 上 fused 与 plain 全部 `torch.equal`；packed 参考与
R030 `residual_bits=3` 逐位一致（`packed_reference_equal_r030=True`）。

## H6/H7：失败 / 除法不是主因

有效轮 3/5（round0 `2272→2340` 与 round2 `2340→2347` 的 SM clock 前后不一致，
保留原始数据但不计入）。有效轮中位数：

| M | fused ms | plain ms | 时间比 | fused TF/s | plain TF/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.461824 | 0.124928 | 3.697 | 9.300 | 34.380 |
| 256 | 0.450592 | 0.123904 | 3.637 | 19.064 | 69.327 |
| 512 | 0.434176 | 0.123904 | 3.504 | 39.569 | 138.655 |
| 4096 | 1.289216 | 0.441344 | 2.921 | 106.607 | 311.410 |

与 R038 v1 的 fused 中位时间比（v2/v1）：M=128 0.934、M=256 0.934、
M=512 0.924、M=4096 0.925。按预登记 H7 ≥0.90 → 运行时除法有贡献（约 7%）但
不是主要成本，R038 的停止结论维持。

## 资源与解释

- `cuobjdump -res-usage`：fused `REG:252 STACK:0 SHARED:1024`，dynamic smem
  32768 B；plain 同为 252 regs。`252 × 128 = 32256` regs/CTA，65536/32256 = 2，
  故每 SM 2 CTA = 8 warps。
- 小 M 的 fused 时间几乎不随 M 变化（0.43–0.46 ms），与 B 字节流规模不符，说明
  瓶颈仍在逐元素解码指令；除法只占其中约 7%。
- H6b（M=256 fused ≥300 TF/s）在单 expert 探针中不可达：同 tile 的 plain 在
  M=256 仅 69.3 TF/s（64 个 CTA）。该门限只对 256 expert 并发的 grouped 聚合
  有意义，R040 起改用 M=4096 的绝对吞吐与 fused/plain 比值。

## 判定

维持 R038 结论：register 填充路径 fused 反量化不进入 W2/grouped/SiLU，不建
C011。主因候选“占用率不足/延迟隐藏不足”交由 R040 用降低每线程累加器与提高
warp 占用的 tile/warp variant 检验。

## 冻结与产物

- driver SHA-256：`f10abd0c8f18f56fcf2f1acdc5b5c87f93475e710e8400eedf16e52b91d3a948`
- CUDA 源 SHA-256：`82f15d8987c00864b10528daa551c047a5ded268110e66343879063bc4a49064`
- 结果：`gemm-probe-v7.json`；原始日志：`gemm-probe-v7.log`
- 边界：单 expert W1、K=N=4096、单一 tile；无路由/W2/SiLU/grouped/memcheck/
  完整 54/9 项 audit/独立构建/官方六档。官方最佳仍为 C010 0.0967。

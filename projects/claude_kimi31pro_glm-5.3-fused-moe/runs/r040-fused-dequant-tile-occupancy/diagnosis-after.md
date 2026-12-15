# R040 结论：提高 warp 占用不改善 fused 绝对吞吐，占用率假设被反驳

## 摘要

H5 在三个新 variant（2/3/4）上均逐位通过。H8 未通过：最好的 fused/plain 比值
是 variant 4 在 M=4096 的 2.34×（门限 ≤1.50×），其 fused 仅 99.8 TF/s
（门限 233 TF/s）。关键佐证是：每 SM warp 占用从 8（variant 1）提到 12
（variant 3）和 16（variant 4），fused 的 M=4096 绝对吞吐没有上升
（106.6 → 74.6 → 99.8 TF/s）；variant 4 的比值改善来自 plain 变慢
（311.4 → 233.0 TF/s），不是 fused 变快。因此“寄存器占用不足、解码延迟无法
隐藏”被反驳，瓶颈是逐元素解码的指令吞吐；按预登记永久停止 CUTLASS 2.x
MmaPipelined register 路径 fused 反量化。

## 方法

- `int8_rb3_fused_gemm_probe_v3.cu/.py`，编译期 `RB3_VARIANT` 选择 tile/warp；
  decode 算术、移位寻址、packed 布局、头字段、输入、种子、warmup/样本、128 MiB
  L2 flush、AB/BA 五轮与 clock 配对协议与 R039 相同。
- variant 1 = R039 配置，直接引用 `r039/.../gemm-probe-v7.json` 作控制，未重复
  运行。variant 2/3/4 各运行一次（5 轮采样）。
- 本 run 仅物理 GPU6；不产生候选、官方分数或 trajectory 点。

## H5：三个 variant 全部通过

`summary.H5_passed=True`（M∈{128,200,256,512,4096} 上 fused 与 plain 逐位相等；
`packed_reference_equal_r030=True`）。bit-plane、符号扩展、scale 索引与
SmemIteratorB 约定在 64×128、64×64 与 8-warp 形状下同样正确。

## 计时结果（有效轮 3/5 each）

| variant | M | fused ms | plain ms | 比值 | fused TF/s | plain TF/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1（控制） | 512 | 0.4342 | 0.1239 | 3.50 | 39.6 | 138.7 |
| 1（控制） | 4096 | 1.2892 | 0.4413 | 2.92 | 106.6 | 311.4 |
| 2 | 512 | 0.2519 | 0.1046 | 2.41 | 68.2 | 164.2 |
| 2 | 4096 | 1.4080 | 0.4853 | 2.90 | 97.6 | 283.2 |
| 3 | 512 | 0.4086 | 0.1034 | 3.95 | 42.0 | 166.2 |
| 3 | 4096 | 1.8432 | 0.4669 | 3.95 | 74.6 | 294.3 |
| 4 | 512 | 0.2417 | 0.0983 | 2.46 | 71.1 | 174.8 |
| 4 | 4096 | 1.3773 | 0.5898 | 2.34 | 99.8 | 233.0 |

时钟：每个 variant 均为 3/5 有效轮；有效轮 SM clock 2377–2422 MHz，memory
clock 12481 MHz。不一致轮保留原始数据但排除。

## 资源（ptxas / `cuobjdump -res-usage`）

| variant | fused REG | plain REG | smem B | CTAs/SM | warps/SM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 252 | 252 | 32768 | 2 | 8 |
| 2 | 164 | 148 | 32768 | 1 | 8 |
| 3 | 168 | 158 | 24576 | 3 | 12 |
| 4 | 126 | 96 | 16384 | 4 | 16 |

（CTAs/SM 由 `65536 / (REG × threads)` 与 smem 共同夹取；variant 2 为 8 warps/
CTA × 1 CTA，实际占用未提高。）

## 门禁判定

- H8a（至少一个 variant 在 M∈{512,4096} 的 fused/plain ≤1.50×）：失败，最好
  2.34×（variant 4，M=4096）。
- H8b（达成 H8a 的 variant 在 M=4096 fused ≥233 TF/s）：失败，最好 99.8 TF/s。
- H8c（资源佐证）：已完成。占用 8→16 warps/SM 未提高 fused 绝对吞吐（106.6 →
  99.8），判定“占用率不足是主因”被反驳。

## 解释

- fused 的绝对吞吐对 tile 形状和占用不敏感（74.6–106.6 TF/s），且小 M 时间几乎
  恒定，符合“每 8 元素 access 的拼码/符号扩展/INT→FP32/乘加/BF16 舍入指令流”
  的吞吐上限，而不是等待内存或等待 warp 调度。
- 缩小 tile 会增加 M-tile 重复解码次数（64×64 tile 在 M=4096 时 2× 于 128×128）
  并降低 plain 的 MMA 效率，因此 variant 4 的比值改善不可用于正向结论。
- 结论：在 CUTLASS 2.x MmaPipelined 的 global→register→shared 路径做逐元素
  fused 反量化不可行；继续调整 tile/warp 不会改变该结论。按预登记永久停止该
  路线。

## 产物

- 结果：`gemm-probe-v8-v2.json`、`gemm-probe-v8-v3.json`、
  `gemm-probe-v8-v4.json`；日志同名 `.log` 与 `.log.launcher.json`。
- driver SHA-256：`8af92e7c2ab3c8b225e309ba4d633502b442af6776b760ed896adc939a65f1a9`
- CUDA 源 SHA-256：`139da354823b2aacb05fcec872a398ae591ddbc3423d21191545d23cfdafb7da`
- 边界：单 expert W1、K=N=4096、CUTLASS 2.x MmaPipelined；无路由/W2/SiLU/
  grouped/memcheck/完整 54/9 项 audit/独立构建/官方六档。官方最佳仍为 C010
  0.0967，严格 >0.1440 与 >0.1500 未达到。

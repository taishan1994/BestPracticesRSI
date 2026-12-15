# R032 预声明：逐矩阵精度隔离（W1/W2 的 INT8-only 与 INT8+INT4）

## 为什么先做这个，而不是直接写 fused dequant MMA

R031 已实测 packed INT8+INT4 流式读取 1493.61 GB/s、反量化开销比 1.00047、与 R030 逐位一致。按同一实测带宽重算，1.53125 B/weight 的六档几何平均在 T=8192 为 C010 水平 0.5416 时只有约 0.1362，即使 T=8192 达到 413/500 理论上限 0.826 也只有约 0.1461。也就是说，**12-bit 权重编码本身不足以严格超过 0.1440**，继续写完整 GEMM 会在错误的字节预算上投入。

先回答一个更便宜、更决定性的问题：W1 与 W2 是否都必须保留 INT4 残差。若其中一个只需 INT8 高位，总字节可降到约 6.68–8.83 GB（1.03–1.37 B/weight），按 R031 实测带宽和 C010 水平 T=8192 估算，几何平均可到约 0.15–0.17，才值得进入 native 原型。

## 预声明假设

在 R030 的固定数值入口上（T=17、seed 42/123/456、nominal/small_hidden/large_hidden、原 atol/rtol、原 reference 与输入缩放），对 routed W1/W2 分别测试四种编码组合，shared 始终保留 INT8+INT4：

| 模式 | W1 | W2 | routed+shared 总字节（B/weight） |
|---|---|---|---:|
| A（对照） | INT8+INT4 | INT8+INT4 | 9.9035 GB（1.53125） |
| B | INT8+INT4 | INT8-only | 8.8298 GB（1.3652） |
| C | INT8-only | INT8+INT4 | 7.7561 GB（1.1992） |
| D | INT8-only | INT8-only | 6.6823 GB（1.0332） |

INT8-only 的语义严格定义为：沿用同一 FP32 per-128 block scale 与同一 signed INT8 高位，把残差码置零后反量化到 BF16；不是重新量化，也不是放宽 scale。字节数按 1.53125 B/weight（12-bit）与 1.03125 B/weight（8-bit+scale）计算，packing 尚未执行。

**H（本轮唯一假设）**：至少 B 或 C 中有一个模式在九 case 上全部通过原容差；A 必须通过以证明测试连接有效，D 的全部结果也必须记录（预期在 large_hidden 失败，用于区分失败来自 W1 还是 W2）。

**否证条件**：若 B 与 C 都至少有一个预定义 case 失败，则 W1 与 W2 都必须保留残差，1.53125 B/weight 的 native 路线在本机无法达到 0.1440/0.1500，停止在该字节预算上构建 fused dequant GEMM，不产生候选、官方分数或 trajectory 点。

## 硬门禁

- 冻结父脚本：R030 driver SHA `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、reference SHA `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`；本驱动独立新建，不修改 R030。
- CPU 单元测试必须证明：`full` 模式与 R030 反量化逐位一致；`high` 模式与“R030 反量化 + 残差置零”逐位一致；gate_high/up_high 的行置零语义正确；模式与字节映射正确；错误模式被拒绝。
- GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，只允许一个可见设备。
- 每个模式恰九条记录（3 seeds × 3 stress），原 `check_correctness`、原 tolerance、原输入缩放；不调容差、不删 seed、不筛 case、不因某模式失败而丢弃其记录。
- 本轮只做数值模拟：不 packing、不 native kernel、不 memcheck、不完整 54 组合、不 9 项 audit、不官方六档、不 candidate、不 trajectory 点、不建 C011。
- 输出文件拒绝覆盖；原始失败与修复日志全部保留。

## 判定与后续

- A 失败：测试连接或语义无效，全部结果作废，不得据此判断 B/C。
- B 或 C 通过：记录最低字节的通过模式，下一轮才考虑单 expert fused dequant + BF16 MMA 原型；仍需完整 54 组合、9 项 audit、独立构建、频率匹配诊断和官方六档后才能声称任何性能或分数。
- B 与 C 都失败：记录 1.53125 B/weight native 路线不可达 0.1440/0.1500，停止该路线，不进入 GEMM。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

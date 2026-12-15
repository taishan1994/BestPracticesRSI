# R036 预声明：完整官方 54 组合数值 gate（rb3/high 与 rb3/rb2）

## 触发原因

R035 在 large_hidden 的四个官方 token 数上发现：

- `w1_rb3_w2_high`（W1 3-bit 残差、W2 high、shared BF16）：1.284047 B/weight，12/12 通过，但最差 `max_excess=-0.04141`，余量薄。
- `w1_rb3_w2_rb2`：1.367056 B/weight，12/12 通过，最差 `max_excess=-0.38408`。
- `w1_rb4_w2_high` 与 `w1_rb3_w2_high` 的通过/失败在官方 `allclose` 判据下发生边界翻转，说明单元素效应不可忽略。

进入 native 之前，必须按项目门禁跑完整官方形状与三个 stress case 的数值模拟：6 shapes × 3 seeds × 3 stress cases = 54 组合/模式。

## 预声明模式

| 模式 | W1 残余 | W2 残余 | 字节 | B/weight |
|---|---|---|---|---|
| `w1_rb3_w2_high` | 3 bit | high | 8,304,721,920 | 1.284047 |
| `w1_rb3_w2_rb2` | 3 bit | 2 bit | 8,841,592,832 | 1.367056 |

shared 始终精确 BF16。官方 shape 顺序：T=4096、4127、1、8192、512、1000。stress cases：nominal（atol 0.08/rtol 0.08）、small_hidden（input[0]×1e-2，atol 5e-4/rtol 0.05）、large_hidden（input[0]×8，atol 1.5/rtol 0.05）。

## 假设

**H1**：`w1_rb3_w2_high` 在全部 54 组合上通过官方 `check_correctness` 判据。

**H2**：`w1_rb3_w2_rb2` 在全部 54 组合上通过。

两模式独立判定；任一模式任一 case 失败即停止该模式，不调容差、不删 seed、不筛 case。

## 额外指标

每条记录同时报告：

- 官方判据的边界量：`max_excess_official = max(|diff| - atol - rtol*|actual|)` 与 `bad_official`（`torch.allclose` 以第二参数幅值计算允许误差）。
- 参考幅值量：`max_excess_ref = max(|diff| - atol - rtol*|expected|)` 与 `bad_ref`。
- `max_abs`、`finite`、`message`。

## 判定

- H1 通过：1.284047 B/weight 通过完整 54，进入单 expert native fused dequant + BF16 MMA 原型设计。若 native 效率能达到 roofline 的约 86%（T8192 0.826 理想下 GM 0.1675 的 86% ≈ 0.144），仍只是理论边界，必须由 native、完整 54、9 audit、独立构建、频率匹配诊断与官方六档验证。
- 仅 H2 通过：1.367056 B/weight 通过完整 54，但 roofline 90% 估算约 0.143，低于 0.1440；先评估 native 达到更高效率的可行性，不直接构建。
- H1/H2 都失败：两条低字节残差方案停止；回到 full（1.533074）也不具备现实性能窗口，weight-only 降精度路线整体停止，不建 C011。

## 门禁

- 冻结 R030、R032 driver 与 reference SHA；新脚本独立，输出拒绝覆盖。
- GPU6 UUID、同一 seed/tolerance/输入缩放；2 modes × 3 seeds × 6 shapes × 3 cases = 108 条记录。
- 只做数值模拟；不 packing、不 native、不 memcheck、不 9 audit、不官评、不 candidate、不 trajectory。
- 原始失败日志保留。

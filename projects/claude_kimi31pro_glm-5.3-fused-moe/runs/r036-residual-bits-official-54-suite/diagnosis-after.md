# R036 结论：完整官方 54 组合数值 gate

## 结果

`suite-v1.json`（2 modes × 3 seeds × 6 official shapes × 3 stress cases = 108 条，`status=completed`，exit 0）：

| 模式 | W1/W2 残余 | 字节 | B/weight | 通过 | 总 bad_official | 最差 official 余量 | large_hidden 最差 official 余量 |
|---|---|---|---|---|---|---|---|
| `w1_rb3_w2_high` | 3 / high | 8,304,721,920 | 1.284047 | **54/54** | 0 | -0.000498（small_hidden） | -0.082861（seed42 T4127） |
| `w1_rb3_w2_rb2` | 3 / 2 | 8,841,592,832 | 1.367056 | **54/54** | 0 | -0.000499（small_hidden） | -0.335522（seed42 T4096） |

- 两模式在全部 54 组合上 `passed=true`，`bad_official=0`、`bad_ref=0`，所有记录 `finite=true`。
- `w1_rb3_w2_high` 的 large_hidden 最差 official 余量为 -0.082861（seed42 T4127，`max_abs=2.0`）；T=8192 的各 seed 余量更宽。
- `w1_rb3_w2_rb2` 的 large_hidden 最差余量为 -0.335522，明显更稳。
- nominal 最差余量约 -0.060、small_hidden 约 -0.0005（small_hidden 的 `max_abs` 仅 1.9e-6，远离 5e-4 的绝对上限），均由官方 `torch.allclose` 以 solution 幅值判据计算。

## 判定

- 按 R036 预声明，H1 与 H2 均通过。1.284047 B/weight（W1 3-bit 残差、W2 INT8-only、shared 精确 BF16）通过完整官方 54 组合数值模拟，是当前最低的数值可行字节点。
- `w1_rb3_w2_rb2`（1.367056）作为数值余量更大的备选。
- 这只说明数值表示在模拟中可行，不是 native kernel、完整 54 实跑、9 audit、独立构建、频率匹配诊断或官方分数。
- 下一步：进入单 expert native fused dequant + BF16 MMA 原型设计；先验证 native 反量化与 R030 编码逐位一致，再测 fused dequant GEMM 的实际效率。若 native 无法接近 roofline（1.284047 在 T8192 0.826 下 GM 上限约 0.1675，需约 86% 才能达到 0.1440），则停止，不产生候选。
- 不建 C011、不产生官方分数或 trajectory 点；官方最佳仍为 C010 的 0.0967。

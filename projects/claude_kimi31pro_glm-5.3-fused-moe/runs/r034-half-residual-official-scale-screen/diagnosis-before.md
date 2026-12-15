# R034 预声明：1.201 B/weight 下 W1 半残差 + W2 INT8-only

## 触发原因

R033 在官方 token 数下证明：

- full（W1/W2 都 INT8+INT4）+ shared BF16 数值通过 12/12，但 1.533074 B/weight 的 roofline 上限仅约 0.145，无现实余量。
- C（W1 high + W2 full）失败 7/12，bad 1–3，`max_excess` 最高 +0.14219，字节 1.201038。
- B（W1 full + W2 high）仅 seed42 T8192 按官方 `allclose` 边界失败，字节 1.367056。
- D（both high）失败 12/12。

W1 有 gate/up 两半（各 I 行）。R032 driver 的 `gate_high`/`up_high` 允许只保留其中一半的 INT4 残差。若整条 W1 都保留一半残差，平均新增 4 bit × 1/2 = 2 bit/weight（W1 占 routed 元素的 2/3），与“W2 全残差”（W2 占 1/3，4 bit）的字节增量相同。因此可在同一 1.201038 B/weight 下比较两种分配：

- C：W1 全部 high，W2 full。
- 新：W1 一半 high、一半 full，W2 high。

## 预声明假设

**H1**：`gate_high`（gate 半 INT8-only、up 半 INT8+INT4）+ W2 high + shared BF16 在 large_hidden 的 T=512/1000/4096/8192、seeds 42/123/456 上 12/12 通过原容差。

**H2**：`up_high`（gate 半 INT8+INT4、up 半 INT8-only）+ W2 high + shared BF16 在同样 12 case 上 12/12 通过。

**H0（对照）**：C（W1 high + W2 full）在同一 run 中复现 R033 的失败，用于确认环境一致；其失败不参与 H1/H2 判定。

## 字节

- W1 半残差：1 + 0.25 + 4/128 = 1.28125 B/weight（只存需要残差那一半的低 4 bit）。
- W2 high：1.03125 B/weight。
- shared：精确 BF16，50,331,648 B。
- 总计 7,767,851,008 B = 1.201038 B/weight；T=1 约 8 expert 291,504,128 B（与 C 相同）。

R031 实测 1493.6111120664903 GB/s、T8192 取 413.246 TF/s（fraction 0.826）时的纯 roofline 上限约 0.17682；取 C010 实测 T8192 fraction 0.5416 时约 0.16481。若以各 shape 理想上限的 90% 估计，约 0.159，仍高于 0.1440；但这是估算，不是 native 或官方性能声明。

## 判定

- H1 或 H2 通过：1.201038 B/weight 的数值方案存在；进入单 expert native fused dequant + BF16 MMA 原型设计。
- H1/H2 都失败：固定 gate/up 半残差在 1.201 不足；下一步只能考虑数据驱动的残差预算（按行选择）或停止 weight-only 降精度路线。不得直接外推到 native。
- 对照 C 必须复现 R033 的失败模式；若环境不一致，暂停判定并检查。

## 门禁

- 冻结 R030、R032 driver 与 reference SHA；新脚本独立，输出拒绝覆盖。
- GPU6 UUID、同一 seed/tolerance/输入缩放；3 modes × 3 seeds × 4 tokens = 36 条。
- 只测 large_hidden；只做数值模拟；不 packing、不 native、不 memcheck、不完整 54、不 9 audit、不官评、不 candidate、不 trajectory。
- 不调容差、不删 seed、不筛 case；任一 mode 任一预定义 case 失败即停止该 mode。
- 原始失败日志保留。

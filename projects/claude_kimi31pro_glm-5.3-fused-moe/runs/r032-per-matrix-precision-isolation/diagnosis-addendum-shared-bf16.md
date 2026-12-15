# R032 追加预声明：routed INT8-only + shared 精确 BF16

## 触发原因

R032 主实验（`simulation-v1.json`）显示四种模式全部九 case 通过，包括 D（routed W1/W2 都 INT8-only、shared INT8+INT4）。这与 R029 的“全权重 INT8 在三个 large_hidden 失败”冲突。`audit-v2.json` 已完成归因：

- R030 的 INT8 高位与 R029 的独立 INT8 编码在四个矩阵上逐位一致（每 seed 4/4 `torch.equal=true`）。
- 把 shared 改为 INT8-only 后，结果与 R029 逐位相同：large_hidden `max_abs` 3.5/4.0/4.125、`bad_elements` 405/418/413、`max_abs_delta=0`、`bad_delta=0`。
- routed full + shared high 在 large_hidden 失败（max_abs 3.625/4.0/3.625，bad 300/288/312）。
- routed high + shared full 在 large_hidden 通过（max_abs 2.0/2.0/2.0，bad 0）。

因此 R029 的失败由 shared expert 的 INT8 误差主导，不是 routed W1/W2。shared 只有 25,165,824 个元素，占全部权重 0.39%，保留高精度几乎不影响字节预算。

## 追加假设

候选最自然的表示是：routed W1/W2 只用 signed INT8 + 每 128 K 元素 FP32 scale；shared W1/W2 直接保留原始 BF16（不做量化，也不做反量化）。这比已经通过的 D（shared INT8+INT4）扰动更小，但必须单独验证，不能由 D 直接外推。

**H**：routed INT8-only + shared 精确 BF16 在 R030 的九个 T=17 case 上全部通过原容差。

字节：routed 6,643,777,536 B + shared BF16 50,331,648 B = 6,694,109,184 B，即 1.0350 B/weight；T=1 约 9 个 expert 为 257,949,696 B。

**否证条件**：任一预定义 case 失败，则该表示不采用；回退到已经通过的 D（shared INT8+INT4），不得声称 shared BF16 可行。

## 门禁

- 冻结 R030、R032 driver 与 reference SHA；新脚本独立，输出拒绝覆盖。
- GPU6 UUID，同一 seed/case/tolerance/输入缩放；恰九条记录。
- 只做数值模拟；不 packing、不 native、不 memcheck、不完整 54、不 9 audit、不官评、不 candidate、不 trajectory。
- 原始失败日志保留；不调容差、不删 seed、不筛 case。

## 后续

若 H 通过，native 原型的设计字节预算为 1.035 B/weight。按 C010 实测各 shape 时间与 R032 的带宽假设，计算受限档在 270–330 TF/s 时六档几何平均约 0.153–0.169，强目标首次存在可操作窗口；但这只是估算，必须由 native 原型、完整 54、9 audit、独立构建、频率匹配诊断和官方六档验证。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

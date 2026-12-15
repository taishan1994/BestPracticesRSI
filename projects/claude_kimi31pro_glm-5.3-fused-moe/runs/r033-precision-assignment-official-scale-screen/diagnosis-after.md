# R033 结论：官方 token 数下的 routed 精度分配

## 结果

`scaling-screen-v1.json`（3 modes × 3 seeds × 4 tokens = 36 条，exit 0，`status=completed`）：

| 模式 | 字节 | B/weight | 通过 | 失败 case | 最大 max_excess |
|---|---|---|---|---|---|
| full（W1/W2 都 INT8+INT4） + shared BF16 | 9,915,334,656 | 1.533074 | **12/12** | — | -0.45918 |
| B（W1 full / W2 high） + shared BF16 | 8,841,592,832 | 1.367056 | 11/12 | seed42 T8192 | -0.02820 |
| C（W1 high / W2 full） + shared BF16 | 7,767,851,008 | 1.201038 | 5/12 | seed42 T4096/8192, seed123 T1000/4096/8192, seed456 T4096/8192 | **+0.14219** |

- full 的全部 12 条 `max_abs=2.0`、`bad_elements=0`，最差 `max_excess=-0.45918`，有充裕数值余量。
- C 的 7 条失败各含 1–3 个 bad element，`max_excess` 最高 +0.14219；是真实容差超限，不是工具错误。
- B 的唯一失败（seed42 T8192）`max_abs=2.0`、`max_excess=-0.02820`、`bad_elements=0`，但官方 `check_correctness` 返回失败：`max_abs_diff=2 max_rel_diff=43689.7 bad=0/33554432`。原因是 `check_correctness` 的 `torch.allclose(ref, sol, atol=1.5, rtol=0.05)` 以 **solution 幅值** 计算允许误差，而本 screen 的 excess 以 expected 幅值计算；存在一个 expected 较大、solution 较小的边界元素，按官方判据超出约 0.005。官方判据是门禁，故 B 记为失败。

## 判定

- 按 R033 预声明，C 任一 case 失败即停止 C；B 在官方判据下有一个预定义 case 失败，即停止 B。
- 只有 full（1.533074 B/weight）在官方 token 数下数值可行。
- full 的纯流式/可达算力 roofline：以 R031 实测 1493.611 GB/s、六个 shape 全部 100% 流式、T8192 取硬件验收 BF16 GEMM 413.246 TF/s（fraction 0.826）计算，GM 上限 **0.14516**；若 T8192 取 C010 实测 fraction 0.5416，则为 0.13530。
- 要严格超过 0.1440，T8192 fraction 必须约 ≥0.7875（约 394 TF/s，即 95% 的 413 TF/s 验收峰值），且其余五个 shape 必须接近 100% 流式带宽。这在真实 kernel 中没有现实余量。

## 决定

- 不在 1.533074 B/weight 的 routed-full 路线上构建 native fused dequant GEMM；不建 C011、不产生候选、官方分数或 trajectory 点。
- 官方最佳仍为 C010 的 0.0967，严格大于 0.1440 与强目标 0.1500 均未达到。
- 剩余唯一有字节窗口的数值方向：提高 INT8-only 的 scale 粒度（每 64/32/16 个 K 元素一个 FP32 scale），在不加残差的情况下降低量化误差，再用同一官方 token 数 screen 验证。该方案字节 1.066/1.128/1.253 B/weight，roofline 上限（T8192 0.826）分别约 0.174/0.188/0.164，具备现实窗口；但必须先通过数值筛选，否则同样停止。

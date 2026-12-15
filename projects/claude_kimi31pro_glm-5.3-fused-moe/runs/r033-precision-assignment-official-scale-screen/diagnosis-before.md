# R033 预声明：routed 精度分配在官方 token 数下的缩放筛选

## 触发原因

R032 `scaling-screen-v1.json` 已否证“routed W1/W2 都 INT8-only + shared 精确 BF16”：

- T=17 的 nine-case addendum（`shared-bf16-v1.json`）九 case 全过，large_hidden `max_abs=2.0`、`max_excess=-0.09375/-0.3125/-0.388867`、0 bad。
- 但同一表示在 large_hidden 的官方 token 数上 12/12 全部失败：
  - seed42: T512 bad=3, T1000 bad=9, T4096 bad=32, T8192 bad=38；max_excess 最高 +0.409375。
  - seed123: T512 bad=2, T1000 bad=9, T4096 bad=24, T8192 bad=45；max_excess 最高 +0.66875。
  - seed456: T512 bad=3, T1000 bad=3, T4096 bad=28, T8192 bad=41；max_excess 最高 +0.4875。
- 所有记录 `finite=true`，是真实容差超限，不是工具错误。

按 R032 追加预声明的否证条件，both-routed-high 方案（D/addendum）停止；不做 packing、不建 native、不产生候选或官方分数。

剩余未在官方 token 数下验证的 routed 分配：

- **full**：W1/W2 都 INT8+INT4（12 bit），shared 精确 BF16。
- **B**：W1 full、W2 high，shared 精确 BF16。
- **C**：W1 high、W2 full，shared 精确 BF16。

## 预声明假设

**H1**：routed full（W1/W2 都 INT8+INT4）+ shared 精确 BF16 在 large_hidden 的 T=512/1000/4096/8192、seeds 42/123/456 上全部通过原容差。

**H2**：B（W1 full/W2 high）在同样 12 个 case 上全部通过。

**H3**：C（W1 high/W2 full）在同样 12 个 case 上全部通过。

三假设独立判定，不因一个失败而调整另两个的容差或 seed。

## 字节预算（本 screen 的 shared 固定为精确 BF16）

| 模式 | W1 | W2 | 总字节 | B/weight | T=1 约 9 expert |
|---|---|---|---|---|---|
| full | full | full | 9,915,334,656 | 1.533074 | 358,612,992 |
| B | full | high | 8,841,592,832 | 1.367056 | 325,058,560 |
| C | high | full | 7,767,851,008 | 1.201038 | 291,504,128 |

R031 实测流式带宽 1493.6111120664903 GB/s 下的纯流式 roofline GM（T8 fraction 0.5416/0.826）：

- full：0.13605 / 0.14596。
- B：0.14770 / 0.15845。
- C：0.16419 / 0.18039。

这些只是字节下限估算，不是 native 或官方性能声明。

## 判定

- full 通过且 B/C 失败：12-bit routed 是唯一可行的降精度表示；但纯流式 roofline 在 C010 实测 T8 0.5416 下仅 0.136，只有 T8 ≥ 约 0.77 才可能严格超过 0.1440，必须由 native 实现与官方六档验证，不能由本 screen 推断。
- C 通过：1.201038 B/weight，纯流式 roofline 0.16419 at T8 0.5416，是唯一同时数值可行且字节有窗口的分配；可进入单 expert native fused dequant + BF16 MMA 原型。
- 仅 B 通过：1.367056 B/weight，roofline 0.14770 at T8 0.5416，需要 native 非常接近流式上限；谨慎推进。
- full/B/C 都失败：所有 routed 8-bit 高位方案在官方 token 数下都不可行，只有 12-bit 也不可行的话，weight-only 降精度路线在本机停止；不得构建 native fused dequant GEMM。

## 门禁

- 冻结 R030、R032 driver 与 reference SHA；新脚本独立，输出拒绝覆盖。
- GPU6 UUID，同一 seed/tolerance/输入缩放；恰 36 条记录（3 modes × 3 seeds × 4 tokens）。
- 只测 large_hidden；只做数值模拟；不 packing、不 native、不 memcheck、不完整 54、不 9 audit、不官评、不 candidate、不 trajectory。
- 不调容差、不删 seed、不筛 case；任一 mode 任一预定义 case 失败即停止该 mode。
- 原始失败日志保留。

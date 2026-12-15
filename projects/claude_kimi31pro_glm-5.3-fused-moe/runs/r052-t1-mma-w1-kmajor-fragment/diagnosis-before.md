# R052 / H24 预登记：W1 K-major fragment，保持全部计算与half-K顺序

## 可反驳假设

R051 的真实对象证明，compact partial 下撤销 W1 `minBlocksPerSM=6` 后的 W1/W2/finish/combine 指令与 cap6 完全相同，不能再用这个编译开关制造消融性能差异。R050 有实际数值与配对数据，但 C010/no-cap 比较 `0.920792122716736 >0.90`、候选 `0.38092800974845886ms >0.350ms`，已失败且不能晋级。R048 的独立 NSYS W1 占主要 kernel duration，但那属于另一窗口，不能拿来拼接收益。

H24：现有 W1 fragment `[E/1,N/8,K/16,32,4]` 使一个 CTA 的不同 warp（相邻 N tile）在 K 方向加载时存在跨 N tile 的布局间隔。将 **W1 权重**预排列成 `[E/1,K/16,N/8,32,4]`，每 tile 内 `[32,4]` lane ABI 与每个 MMA 的 K 顺序不变。让八个相邻 N tile 的 warp 在同一 K tile 上的片段连续。这个假设必须由真实 pack 数值、独立 partial 和计时验证；不能由理论连续地址推断 DRAM/bandwidth 改善。

## 数据与指令不变量

- W1 仍为两个 CTA 分 `[0,2048)`/`[2048,4096)`，每 CTA 保留一条完整 loop-carried FP32 accumulator 链，HMMA tile 与 K 遍历顺序不变；然后固定 low-half+high-half FP32 finish、gate/up BF16 round-trip、FP32 SiLU*up、BF16 hidden。
- W2 fragment 仍为 `[E/1,N/8,K/16,32,4]`，W2 指令、单链 K 顺序、hidden/down/combine 及真实九路 route-weighted sum 不变。R051 已证明移除 cap target 本身无指令差异；此处不再把编译目标作为独立性能变量。
- 真实8个 routed experts及shared expert全权重的 BF16 排列只在 correctness/timing 之前完成。无weight数值量化、top-k/K删减、answer cache、输出省略或native/global shape修改。A只有1个真实token，15个zero-padding MMA行不算工作量。
- 新w1 pack地址为 `Ntile*128 + Ktile_global*(HIDDEN/8)*128 + lane*4`（BF16元素计）；新w1 shape为`[E/1,K/16,N/8,32,4]`。W2继续使用`Ntile*(K/16)*128 + Ktile*128 + lane*4`。

## 静态与工程准入

- 新canonical CUDA/driver/unit、frozen source、独立SM120 `.o/.so`、完整SASS、resource、SHA256。
- 真实W1 `<=42 registers`、API理论6 CTA/SM以内、全kernel stack/local=0；W1仍有四个展开HMMA与一条实际loop-carried FP32 chain；W2指令文本不变，finish store存在且无HMMA。
- 实际pack逐tile验证每lane BF16坐标、低半末tile K2032、高半首K2048、K major不重合tile、routed及shared weight、原weight storage不变。unit验证两个half partial、hidden/down/output、动态和重复expert、输入重算、独立output/ workspace。
- 编译/指令/资源/content guard失败不进入正式forward。unit通过不等于H20a或官方分数。

## 正式数值与速度拒绝条件

- 不修改reference、native shape、stress或tolerance。固定seed 42/123/456，nominal/small_hidden/large_hidden，C010及R052共18条主记录，全部finite且bad_elements=0；这不是native54。
- seed2026，五轮AB/BA，主pair每实现每轮10 warmup+15 samples、每sample前128MiB L2 flush、CUDA event median，保存全150 samples和每轮起止SM/MEM clocks；至少3组起止相同的有效pair。无best-sample selection，不删除invalid轮。
- 晋级同时要求median时间比 `R052/C010 <=0.90` 及R052 median `<=0.350ms`。若未达标就如实记录失败，不改阈值、不挑选窗口、不跨频率拼接。
- 通过T=1仅是后续生产候选、weight identity/version mutation、_apply/load_state_dict/workspace/stream验证、native54、memcheck、9 audit和独立官方六shape的必要条件。不得从T=1推导官方peak_fraction。

固定UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，launcher在CUDA import前设置设备及`TORCH_CUDA_ARCH_LIST=12.0`。无hardware counter时不声称实测DRAM/occupancy/stall/MFU。knowledge_uses为空，不使用网站或其他模型优化trace，不commit/push。

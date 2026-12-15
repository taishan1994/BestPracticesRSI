# R053 / H25 预登记：W1 每lane 128-bit读取两个K16 fragment

## 可反驳假设

R052真实K-major W1 fragment `[E,K/16,N/8,32,4]` 完整通过18条T=1数值，3/5同频有效，150 samples均保存，但median `0.38092800974845886ms`、相对C010 `0.9117647457448665`，联合门限失败。它不能作为C011。没有本轮独立W1 profiling，不能把R052的whole-call差异归因于某一kernel或实测cache/bandwidth。

H25：将同一warp、同一lane对连续两个K16 B fragment的**两个独立8-byte读取**改为一个对齐16-byte读取，真实减少读取指令/地址宽度，可能增加memory request效率或可用in-flight数据。这个性能方向必须由真实编译、指令与计时反驳或验证，不能由LDG宽度预测加速。

## 数据布局、数值与覆盖

- W1 pack改为 `[E/1,K/32,N/8,32,2,4]`。最后两维为`K piece in {0,1}`、原fragment的4个BF16；physical每lane连续8 BF16=16 B。W2继续使用 `[E/1,N/8,K/16,32,4]`。
- W1地址：`Kgroup*(HIDDEN/8)*256 + Ntile*256 + lane*8`（BF16元素），`Kgroup=k/32`；half-K从Kgroup64开始。一次`uint4`对齐读取，先`b.xy`完成K16 piece0的原MMA，再`b.zw`完成piece1的原MMA；两个输入A分别位于`k`和`k+16`。
- 仍为每CTA一个连续FP32 accumulator链、循环步长K32；R047已实际测试的warp内双accumulator不是本候选，不复用其两个最终结果相加或双链。
- 保留完整两个half-K partial、固定low-half+high-half FP32 finish，gate/up BF16 round-trip、FP32 SiLU*up、BF16 hidden，真实W2与8 routed+shared combine。只预排列全部真实BF16权重，且在correctness/timed call前完成。
- 不减少weights/K/top-k、不缓存答案、不量化、不省略native/global shape或输出；A只有1个真实token，其余15个zero-padding不算有效工作量。workspace仍405504 B。

## 真实静态拒绝条件

- 固定UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，在CUDA import前绑定SM120 `TORCH_CUDA_ARCH_LIST=12.0`，独立编译命令`-gencode=arch=compute_120,code=sm_120`。
- canonical/frozen source、真实`.o/.so`、完整SASS/resource/ELF、SHA256。W1必须存在真实`LDG.E.128`；每4-unrolled body预期的8条BF16 HMMA由实际SASS逐条跟踪，必须形成**一条**覆盖跨迭代backedge的FP32 C链。
- W1 `<=42 registers`，API理论6 CTA/SM，全kernel stack/local=0；W2指令体保留R052，partial/down/finish store存在，finish无HMMA。API理论blocks非实测active occupancy。
- 实际pack逐lane检查两个K piece、多个不同的N/Kgroup、低半最终K2032及高半首K2048、routed/shared、连续stride和16-byte地址；验证source weight不变。unit仍覆盖真实partial/hidden/down/output、动态/重复expert、输入重算和独立输出，另验证W1 misaligned storage在launch前被拒绝。
- 静态或unit未通过不进入正式probe；工程unit不是正式H20a或官方分数。

## 正式数值和同频联合门限

- 不修改冻结reference/C010、stress或tolerance。固定seed42/123/456，nominal/small_hidden/large_hidden，两者共18条主记录，全部finite且bad_elements=0。
- seed2026，五轮AB/BA，每实现每轮10 warmup+15 samples，每sample之前128MiB L2 flush；CUDA event median。保存全150 samples、每轮起止SM/MEM clocks和AB/BA ordering，至少3组起止相同有效pair；无效轮次不替换、不删除、无best-sample选取。
- 晋级需同时 `median(R053/C010)<=0.90` 且 `median(R053)<=0.350ms`。失败保留记录，不得以接近阈值、不同频率窗口拼接或R050/R052历史结果虚构达线。
- 通过仅允许进入生产候选的weight identity/version、_apply/load_state_dict/workspace/stream验证，之后native54、memcheck、9 audit和独立官方六shape；T=1无官方peak_fraction。

本轮无新knowledge cards、`knowledge_uses=[]`；不使用网站或其他模型优化trace；不commit/push。

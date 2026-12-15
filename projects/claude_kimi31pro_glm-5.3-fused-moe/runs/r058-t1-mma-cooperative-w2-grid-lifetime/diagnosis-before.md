# R058 / H30 预登记：缩短 cooperative grid handle 的生命周期

R057-v1 的完整 W2 双 K-half 数学已冻结并通过完整映射审计，但真实对象为 40 registers、理论 6 CTA/SM、8-byte stack；实际 SASS 一次 `STL.64` 和六次 `LDL.64`，因此 unit/H20 均未执行，正式 correctness/timing 都是 0。父证据保留。

本候选只移除跨整个 kernel 保存 `cooperative_groups::grid_group grid` 的局部变量。三个位置分别构造临时 `cooperative_groups::this_grid()` 并立即调用 `.sync()`。它仍是 **三处真正完整的 grid.sync 和同一个真实 `cudaLaunchCooperativeKernel`**；三处之间 W1/finish/W2 的依赖、全部 partial/hidden/W2 数据及 fixed-order combine 均不变。没有普通 launch 回退、显式 counter 初始化、atomic reduction、cache 或量化捷径。

保持 R057 的 1128×256、`[576,2]` W1/W2 virtual tiles、24 个额外 tile、W1 pair128 unroll2、W2 unroll4、低半+高半 FP32 后 BF16 down、shared-first/0..7 routed、405504 B 原 workspace 之外新增的 FP32 W2 partial 组成 **626688 B**、pack/host validation 和官方 correctness/tolerance/timing protocol。

必须先独立冻结 canonical CUDA、driver、unit。门限仍为：SM120，fused **<=40 registers、理论 >=6 CTA/SM、1128 cooperative fit、stack/local=0、runtime shared 32 B、reserved-inclusive 1056 B、8 条 BF16 HMMA（W1/W2 各一个完整单 FP32链）、两条 W1 128-bit load**。检查原 grid membar/arrival/wait/invalidation/yield 协议、所有 compiler divergence slow path 均无额外 grid 操作，所有 EXIT 位于第三条 grid dependency 之后。失败则正式 unit/H20 继续为 0，不降低门限。

源映射/资源/SASS通过后执行一个无 skip unit：两个 W2 partial K half 的真实数值和非原点/边界、reference、workspace poison 后 16 次 bitwise deterministic、独立 output storage、fresh input/route、16 B 对齐拒绝。然后完整 H20：18 条、三 stress、全 finite/bad_elements=0；五轮 AB/BA，每实现每轮 10 warmup+15 samples、128 MiB flush，保留全部 150 samples 和至少三个有效同频轮。**晋级门限保持 median(R058/C010)<=0.90 且 median(R058)<=0.350 ms**，不拼接 R056/R057 其他窗口。

这不是生产或官方成绩；native54、memcheck、9 audits 和独立官方六 shape 仍需后续完成。`knowledge_uses=[]`，不使用其他模型或网站的优化 trace，不 commit/push，不删任何旧失败证据。placement 只是辅助 microkernel 的 `%smid`，不是实测 active occupancy/带宽；没有硬件 counter 就不宣称这些指标。

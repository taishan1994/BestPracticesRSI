# R054 / H26 预登记：W1 pair128、两段展开、单FP32链

## 可反驳假设与区别

R053真实SM120编译证明W1 `[E,K/32,N/8,32,2,4]`可产生4条128-bit B loads和8条单链HMMA，且W2不变、全kernel零spill；但W1是44 registers、API理论5 CTA/SM，未达到预登记<=42/6，故0 unit、0正式数值、0 timing samples。它没有运行MMA forward，既不能宣称数值通过或128-bit性能，也没有kernel-level profile。

H26：仅将W1 `#pragma unroll`由4降到2，降低同时存活的B/A数据和地址相关寄存器，尝试在保留128-bit读取的同时回到42-register/理论6 CTA预算。每个实际unrolled body预期两条128-bit B loads、4条连串HMMA；K64，保持相同全K覆盖和原序MMA。

这不是R051 launch-bounds移除，不是R049强制minBlocks6/spill，不是R047两条独立accumulator链，也不是R053源码或对象的重新计时。W1 half-K两CTA、compact partial `[2,9,4096]`、单FP32链、low+high固定finish、BF16 gate/up roundtrip/SiLU*up/hidden、W2及九路combine不变。

## 静态与数据不变量

- W1 `[E,K/32,N/8,32,2,4]`，每lane piece0+piece1共8 BF16=16 B，`uint4`一次读取；先b.xy再b.zw且分别消费`k`/`k+16` A，loop K步长32和half offset K64 group均不变。
- 每body预计两条实际`LDG.E.128`、4 HMMA；以SASS真实HMMA和backedge检测跨越两个K32迭代的**一条**FP32 C链，不得将不同的独立二人链误当单链。
- W1<=42 registers、CUDA API theoretical 6 CTA/SM，全kernel stack/local=0，W2/finish/combine保留输出store，finish无HMMA；W2实际指令体必须继续保留。
- 每lane pack/stride/16 B对齐、非原点、K2032/K2048边界、routed/shared、source未改写、partial/hidden/down/output、重复/动态expert、输入重算、独立输出和misalignment拒绝沿用R053 unit源码；只在独立R054 canonical/frozen文件中更换driver extension/build identity。静态退出非零则不运行unit或H20。
- 固定UUID，CUDA import前由launcher设置`CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`、`TORCH_CUDA_ARCH_LIST=12.0`；编译命令`sm_120`。资源/SASS不是active occupancy、cache/DRAM/stall或实测kernel duration。

## 正式验收不变

- 若静态且unit通过，冻结原reference/C010、tolerance和seeds42/123/456三stress，共18条主correctness records，全finite/bad_elements=0。
- seed2026，五轮AB/BA，每实现每轮10 warmup+15 samples，每sample之前128MiB L2 flush，CUDA event median；保存所有150 samples和每轮起止clock，至少3有效同频配对，无效样本不替换或删除。
- 晋级同时要求`median(R054/C010)<=0.90`且`median(R054)<=0.350ms`；不满足即失败保留证据，不拼接其他轮次或R053（没有samples）的成绩。
- 通过才走生产对象/weight identity/version/_apply/load_state_dict/workspace/stream验证、native54、memcheck、9 audit和独立官方六shape。本轮T=1没有官方peak_fraction，不加入C011。

`knowledge_uses=[]`，不使用其他模型/网站优化trace；不commit/push。

# R053 / H25 后验：真实128-bit读取成立，但44 registers/理论5 CTA/SM静态拒绝

## 实际执行

- 独立canonical/frozen源通过逐字节hash核验；timed function AST与R052相同。真实SM120对象编译成功，compiler命令实际包含`-gencode=arch=compute_120,code=sm_120 -O3 -lineinfo`。
- CUDA源sha256 `d2604a8db4d90b2d6f2ab2904eb231af7f5219e50cb28ad09f41bfd2084ed6dc`。
- `compile-resource-v1.log`为真实静态失败，不是编译器错误、unit失败或正确性失败。
- W1资源：44 registers，CUDA API theoretical 5 CTA/SM；stack=local=0。W2 40 registers/理论6；finish 38、combine 37/static shared 1056 B；全kernel stack/local=0。
- W1实际有4条`LDG.E.128.CONSTANT`，8条BF16 HMMA组成单条跨迭代FP32 C链；entry CS2R R28, SRZ，backedge target 0x2f0/来源0x6c0。
- 实际W2指令体与R052相同；finish保留store、无HMMA。这些均为SASS/resource证据，不是实测占用率、cache、DRAM或kernel duration。

## 拒绝、数值和执行边界

- 预登记要求W1<=42 registers且API理论6 CTA/SM；实际44/5，两项均失败。未运行unit，故工程fragment/unit/misalignment要求尚不由本轮测试。0正式correctness records、0 timing samples、0 warmups；没有H20a/H20b结果。
- 未创建生产候选；未执行native54、memcheck、9 audits或官方六shape；official_peak_fraction=null。官方轨迹仍C001 0.0908、C004 0.0939、C008 0.0953、C010 0.0967。
- 没有放宽资源门限以继续timing，没有启动R049式强制6-block spill实验，也没有使用其他模型/网站优化trace。
- 本轮没有有效样本能支持或反驳128-bit B读取的性能HO；仅真实反驳了“当前四段展开/双K16实现可以留在42 registers”的假设，不能把5 CTA/SM编译结果归因于launch-bound。

## H26下一步

保留W1 `[E,K/32,N/8,32,2,4]`、每lane一个16-byte B读取、先piece0后piece1的原K顺序、单FP32链、原finish/W2/combine不变；仅将W1循环展开粒度从4降至2，比较实际指令和资源。它不重复R051的launch-bounds移除、R049的强制minBlocks spill或R047的双accumulator。

预期H26每四段unrolled body变成两段展开、4 HMMA，保留两条真实128-bit B loads；需要重新真实编译并验证实际loop-carried链，不能由循环参数推断。若未达到<=42/理论6/零spill则再次静态拒绝；若通过，才沿用R053已冻结数值容差、18条主记录、五轮AB/BA和联合`<=0.90 && <=0.350ms`验收。

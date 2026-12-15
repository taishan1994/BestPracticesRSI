# R052 / H24 后验：W1 K-major fragment 数值通过，联合速度门限失败

## 真实对象与准入

- canonical/frozen CUDA、driver、unit 独立保存，源 SHA256 分别见 `source-audit-v1.json`。实际 probe CUDA SHA256 `b4f79f4501e66ae87020a6acb35ca7e2e65c6af278ec675763896e7d0dfb991f`。
- 实际 SM120 编译命令为 `-gencode=arch=compute_120,code=sm_120`，不是编译成功即分数。unit object 和实际 timed object 各自获取完整 SASS/resource，后者另有 SM120 ELF 清单。
- W1/W2 都 **40 registers**、CUDA API 理论6 CTA/SM、stack/local=0；W1 仍有四个展开 BF16 HMMA 和一条 `[3,0,1,2]` 的跨迭代 FP32 C-dependency chain，W2/finish/combine 保持。K-major 使 W1 指令文本与 R050 不同，unit/timed 的四个 kernel 指令文本和资源逐项一致。理论6 CTA不是实测occupancy。
- 地址为 `Ntile*128 + Ktile_global*(HIDDEN/8)*128 + lane*4`（BF16元素计），W1 host pack为 `[E/1,K/16,N/8,32,4]`，W2仍是 `[E/1,N/8,K/16,32,4]`。每tile `[32,4]` BF16 fragment ABI、低/高K半、MMA顺序、low+high FP32 finish、BF16 gate/up round-trip、SiLU*up、完整W2及九路权重combine均保留。

## 实际数值与计时

- GPU UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，环境在CUDA import前绑定SM120。正确UUID的 unit `Ran 1 test in 1.111s`、`OK`、0 skip，覆盖非原点W1片段、最终K tile、K2032/2048边界、routed/shared、两partial、hidden/down/output、重复/动态expert、输入重算与独立输出。
- 正式T=1为3 seeds×3 cases×2 implementations，共 **18/18通过**，全finite，bad_elements=0。small_hidden沿用0.0005/0.05，large_hidden沿用1.5/0.05，nominal沿用0.08/0.08。无 native54，不把工程unit阈值冒充正式tolerance。
- seed2026，五轮AB/BA，每实现每轮10 warmup、15 samples，单sample前128MiB L2 flush，CUDA event median。共 **150 samples全部保存**。
- 有效轮次 **3/5**，按每轮起止SM/MEM clock一致判定；无效轮次没有被替换或删除，也没有选取最佳sample。
- C010 median **0.4177919924259186ms**；R052 median **0.38092800974845886ms**；时间比 **0.9117647457448665**，speedup **1.0967741455972282**。
- 联合门限失败：`0.9117647457448665 >0.90`，且 `0.38092800974845886ms >0.350ms`。speedup只用于描述这次T=1配对，不是官方成绩或peak_fraction。

## 误差、诊断边界与后续

- prep脚本经历unit根路径、不存在的变量检查、嵌套wrapper定位和已有analyzer检查错误，均发生在真实编译/forward前。两次launcher路径大小写/空格错误保留了原始错误目录与日志，没有覆盖或删除。随后直接核验canonical/frozen字节与不变量才进入编译。上述host helper错误不计为kernel或数值失败。
- 第一个probe verifier把每个seed/case的两条实现记录预期误写为一条，在对象转储前停止；v2修正计数，重新从原始结果复核。它不是repeat timing，也没有改变任何raw records/tolerance/阈值。
- `probe.kind`继承的legacy字符串仍为compact_partial，但实际variant为`mma8w1kkmajor`且`tile.w1_layout`明确记录K-major；不得据此把它当成R050新窗口或重复测分。
- 本轮无NSYS/NCU，不能把总时间差拆成W1/W2收益/退化。R052的绝对median恰与R050历史median的一个数相同，不代表窗口、W1阶段或对象相同。无硬件counter时不声称DRAM、stall、cache hit、active occupancy或MFU；逻辑选中权重字节/时间不是实测DRAM带宽。
- 静态、unit、数值、同频计时和timed object均完成，但H20b失败，因此没有生产候选、C011、native54、memcheck、9 audit或官方六shape结果，官方轨迹点保持C001/C004/C008/C010。
- 后续H25拟改变**真正B读取宽度与寄存器打包**：W1在一个16-byte `uint4`中加载两个连续K16 fragment的对应lane数据，使用`b.xy`然后`b.zw`依次完成两个原顺序MMA，保持**同一条FP32累加链和完整K顺序**，不重复R047的双accumulator路线。必须重新验证每lane Ktile0/Ktile1、实际LDG.128、资源和全部正式验收，不能把编译器改动包装成已测带宽收益。
- 没有使用知识卡、网站或其他模型优化trace；未commit/push。

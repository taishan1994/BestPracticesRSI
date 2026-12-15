# R047预登记：仅W1交错双FP32累加链

## 父结果与证据驱动

R046使用真实BF16 m16n8k16、N=1单实行A、weight-only fragment layout和九路真实
shared/routed运算，18/18数值通过finite，5/5同频配对为
`0.3686400055885315ms / C010 0.42905598878860474ms`。
时间比0.859188580≤0.90通过，但绝对门限0.350ms未通过，H18整体失败，没有C011。

R046的原编译主对象SASS显示，展开的四条W1 HMMA通过`R16→R12→R8→R20`回边
形成串行C依赖。NSYS只捕获10次marked target forward，W1/ W2/combine各10次。
其中W1 median 255333ns，W2 99650ns，combine 4544ns。W1/W2逻辑选中权重字节
分别为301989888B和150994944B/median，约1.183TB/s和1.515TB/s；这些不是DRAM
counter。NCU已实际以ERR_NVGPUCTRPERM失败，没有stall/cache/DRAM/MFU实测权限。
PROFILE时钟[2280,12481]为主，与正式2422MHz不同，仅用于阶段定位，绝不混入正式timing。

## H19a：隔离单一W1数据流变化

新独立源/独立extension/独立build保持：
- E=256，8 routed IDs及真实dynamic weights，shared expert，H4096，I2048；
- mma m16n8k16 BF16 A/B、FP32 C，A仅首行有效，15行零padding；
- 原九条route、所有实际selected权重全部读取并进入MMA，8-wide column lane映射；
- 576 block×256 threads、8独立warp、每block64原始列，原110592B workspace；
- 完全相同weight-only `[E/1,M/8,K/16,32,4]` BF16 fragment permute和storage；
- W1 gate/up double BF16 round-trip、FP32 SiLU*up、BF16 hidden，W2及combine源码保持。

仅W1每32-wide K跨两个16-wide K tile：偶数tile进入一个从零开始的FP32 accumulator组，
奇数tile进入第二个从零开始的FP32 accumulator组；结束后四路独立FP32相加，再进入原epilogue。
不减少K、不改变dtype、不缓存结果。数学求和顺序有变化，因此不预称bitwise与R046相同；
使用原正确性适配器和原tolerance，不将工程单测阈值冒充tolerance。

先运行GPU unit：逐lane B fragment坐标、W1后续tile、原权重不变、packed storage独立、
动态重复IDs与改ID、改输入重算、hidden/down/output及独立输出storage。再运行完整T=1
seed42/123/456×三种stress×C010/reference和R047/reference，共18条。
**18条全passed且finite才准许H19b计时；任何一条失败不写completed gate，禁止降至min-select。**

## H19b：保持原门限，不为接近门槛放宽

同一真实GPU UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，launcher在导入CUDA
前mask，driver核对实际UUID/设备平台；同一C010原始packed数值来源、seed2026与相同inputs。
weight-only pack在正式调用前完成，output allocation与3个真实kernel仍在每次forward执行。

每实现每轮10 warmup+15 samples，每sample前128MiB L2 flush、CUDA event timing；
AB/BA共五轮，每轮before/after SM/MEM clocks完全相等才有效，有效≥3组。
保留全部150个正式sample，按有效round median再取median，不取min、不跨频率窗口。

**R047/C010时间比≤0.90且R047 median≤0.350ms，两项都必须通过。**
不满足即不晋级C011。profile不能替代新gate；即使是接近门槛，也不事后降阈值或改baseline、
reference、benchmark、stress、tolerance、top-k与输出协议。

若失败，先closure本轮具体W1交错链，详细比较W1 register/SASS和数值误差；没有counter权限
不能宣称已证明W1由stall主导。若通过，才另轮复制C010做一个真实dynamic-exp路由的C011，
加载/转换参数identity/version cache和`_apply`失效语义必须保留，其余T>1仍沿用C010；
之后仍必须完成原生54、memcheck、9 audit与原六shape benchmark，不将本探针包装成官方分数。

不读取其他模型或网站优化trace，不使用发明的方法/数据，不commit/push。

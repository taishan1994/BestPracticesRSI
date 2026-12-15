# R023：C008冻结源码的六档严格配对复测

## 已有证据

R022的T=1、8192、1000、512全部通过nominal correctness，baseline与candidate的max_abs分别完全一致。每档3轮中只有后2轮使全部调用前后的SM clock、memory clock与event reasons完全相同；只使用这2轮计算诊断speedup。T=8192两轮baseline/candidate median分别为14.223552/13.722304与14.259168/13.748352 ms，对应1.036528×、1.037155×；T=1000为1.011988×、1.010572×；T=512为1.003835×、1.001480×。T=1两轮为0.619680/0.628288和0.639872/0.673792 ms，对应0.986299×、0.949658×；原始样本范围约0.51–0.70 ms，波动较大。以上是观测性clock bracket，不是锁频或连续时钟证明。

R022 packed-cache/state检查以相同CUDA源码通过5项correctness行为检查；interleaved W1在routed/shared参数上共150组`[E,K,M]`物理地址sample全等比较通过。CPU 7项mapping、packing反例与launcher测试通过；这些辅助检查不是54组合或独立route audit。

## 本轮操作

不修改候选、baseline、参数cache、tile、权重布局或数值链。按官方顺序4096、4127、1、8192、512、1000重跑同seed 2026的diagnostic pair，使用同一reference state_dict、10 warmup、15 samples、128 MiB L2 flush、AB/BA，增加为5轮以取得更多相同bracket数据。缺失T=4096、4127不能由其他shape推断。

若配对通过，再决定是否运行未修改的54组合official check、独立9项route/state audit和六档原始benchmark；后者不会因为本run而自动获得结论或进入trajectory。官方分数只有在实际执行原benchmark后产生。

## 五个方向与边界

- 调度：C008只将首段pair epilogue及gate/up物理布局纳入设计，second GEMM保持C004。
- 计算：真实FLOP不变，仍按T×452,984,832计算；减少中间张量读写的理论逻辑量不能当作实测DRAM bytes。
- 访存：R022长shape结果表明瓶颈可能变化，但无NCU counters，不计算实测MBU、occupancy或sector效率。
- 通信/重叠：单GPU，无集合通信；不增加异步overlap。
- 小shape：T=1仍是待复现风险，不能由长shape收益抵消未测噪声。

物理GPU6 UUID、masked CUDA device 0与`nvidia-smi -i 6`保持对应。没有使用其他模型的trace、源码或结果，没有锁频或修改硬件权限。

# R016：C007修改warp shape（运行前）

C006复用了C004的packed布局，并以A=N/B=N的cuBLAS grouped调用在T=1/8192/1000/512通过nominal，但长序列退化约15%，T=1000约退化1.5%–2.1%，T=512无一致正收益。因此淘汰，不回写C004。

C007重新从C004隔离，唯一CUDA配置变化：warp shape由`64×64×32`改为`32×64×32`。threadblock仍为`128×128×32`、instruction仍为`16×8×16`、stages仍为4，device-only scheduler及clone的packed `[E,K,M]`权重、cache invalidation、路由和epsilon/scatter/激活/归并不变。不是重新引入已淘汰的C003 64×128 threadblock或C005 128×256 threadblock。

R007 profile CSV实际记录该C004 kernel grid188、128 threads/block、254 registers/thread、约0.066 MB dynamic shared memory。这里的寄存器与grid只是launch配置，不是实测occupancy或warp efficiency；也不假定简单相除等于实际驻留CTA。假设更细粒度的warp M划分可能改变mainloop指令并行和资源利用，总FLOP、K reduction及真实专家集合不变。

调度/计算为单因素warp配置测试；访存、通信、重叠、权重cache均保持，没有第二轮hidden fusion或async metadata。若编译静态模板不接受该warp，则明确为构建失败而非性能收益。

配对为C004/C007、seed2026、T=1/8192/1000/512，双方nominal必须先通过，然后10 warmup、15 samples×3 rounds AB/BA，逐样本L2 flush。每call前后观察物理GPU6的SM/memory/event reasons；仅整轮全部括号严格一致的round给speedup，不锁频也不补造缺失值。局部指标不写入官方轨迹，正收益后仍须完整54+9/9 audit+原始六档官评。

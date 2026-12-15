# R015：C006修正B布局后的实际配对（运行前）

C006仍只打算替换C004的两段grouped GEMM，其余操作/cache/数学保持一致。R013为NVCC调用接口错误，R014为cuBLAS首次调用的非法参数，均未执行任何有效正反向计时；不能当作性能测试负结果。

地址映射重新明确：A的packed `[K,M]`直接对应ColumnMajor `[M,K]`，A=N；激活的每行`[token,K]`也直接对应ColumnMajor `[K,token]`，B=N，leading dimension为K；输出每行`[token,4096]`对应ColumnMajor `[4096,token]`，D与原workspace相同。旧C001只提供已经用过的cuBLAS grouped调用签名核查，实际C004/C006的值布局由自己的pack函数和地址推导得到；此前R014 B=T是错误的，不继续沿用。

先在T=1完成nominal口径检查，失败即停止，不进行长时间配对；成功后顺序为T=1/8192/1000/512。每档双方相同输入、10 warmup、15 samples×3 rounds AB/BA，L2 flush；严格整轮相同SM/memory/event reasons才能给speedup，不锁频，不自动补造缺失round。任何局部结果都不是官方分数。

全量化验收仍为54组合+9/9 audit+原始六档，局部收益不足以替代；若主要shape退化或无一致收益即淘汰。五向诊断、父候选及瓶颈证据沿用R013 before；这轮没有顺带加入新tile、fusion或异步优化。

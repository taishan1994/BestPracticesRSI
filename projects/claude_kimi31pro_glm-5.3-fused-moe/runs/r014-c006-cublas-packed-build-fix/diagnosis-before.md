# R014：C006编译接口修复后的配对（运行前）

沿用R013 `diagnosis-before.md`的瓶颈、唯一候选变化、五向分析和门禁。R013只有C006 NVCC调用接口错误，没有执行候选，故本次不是接受旧失败结果继续提速。

修复限于：`problems[i].m/n/k`改为`m()/n()/k()`；按照本机`cublas_api.h`中`cublasGemmGroupedBatchedEx`的实际签名，在beta后传一个输出`Carray`、CUDA_R_16BF和`ldc_array`，随后传`group_count`、`group_size`和`CUBLAS_COMPUTE_32F`。没有重复原误传的第二个D指针。A=N/B=T的packed `[K,M]`布局和矩阵数学不变，C004其他路由/cache/中间张量全部不变。

R013原始编译log与失败hash继续保留；R014使用新的build目录，并单独保存修复源及工具hash。若运行成功使用T=8192/1000/512/1，同输入10 warmup×15 samples×3 rounds交错AB/BA，只有全轮完全同SM/memory/event reasons的括号给speedup。频率只是观测，不锁频；补齐的三个shape仍只是局部诊断，不自动获得官方score。

停止和晋级原则不变：nominal失败或主要shape一致退化即不晋级；即使有局部收益也不能替代完整54组合、9/9 audit和原始六档官评。

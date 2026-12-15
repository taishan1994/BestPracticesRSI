# R014：修复构建后的cuBLAS参数失败（未启动计时）

C004与C006此次均构建完成，model初始化进入首个T=8192的warmup时，cuBLAS返回状态7，原始log有`** On entry to GEMM_EX parameter number 12 had an illegal value`和`RuntimeError: cuBLAS packed grouped GEMM failed: 7`。没有完成nominal检查，没有任何paired计时样本或speedup。

追踪实际地址映射发现：packed A底层为`[K,M]`，等价于ColumnMajor `[M,K]`，故A=N；但激活底层每行仍是`[token,K]`，等价于ColumnMajor `[K,token]`，应是B=N而不是B=T。原先R013的A=N/B=T推导错误，使B维度/leading dimension与真实token count不一致。`GemmCoord`访问器和cuBLAS实际API签名在R014已修对。

修正为A=N/B=N，其他数值路径不动。没有降低精度、换reference或强行跳过cuBLAS错误。R014的log、修复前源hash和失败权限标记保留；用新R015先跑T=1，再跑T=8192/1000/512。只有数值通过后才执行交错计时，仍要求整轮同SM/memory/event reasons。此失败不能用作cuBLAS路径的性能结论。

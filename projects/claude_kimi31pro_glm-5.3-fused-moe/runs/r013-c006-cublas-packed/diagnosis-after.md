# R013：C006首次构建失败（无性能测量）

C004扩展构建成功，C006在NVCC阶段失败，随后`compare_moe.py`退出1。没有创建C006 .so，没有运行候选forward，也没有数值或配对计时结果。

`paired-c004-c006/compare.log`保留完整NVCC输出。错误为：
1. 把`GemmCoord::m()/n()/k()`访问器写成`m/n/k`，导致pointer-to-bound-function编译错误；
2. 把CUTLASS的A/B/C/D数组习惯套到cuBLAS，多传了一个C/output数组及其类型和leading dimension。实际`cublasGemmGroupedBatchedEx`签名在beta之后只有一个输出`Carray/Ctype/ldc`，之后才传group_count/group_size/computeType。

已直接读取本机`third_party/cutlass-4.3.5/include/cutlass/gemm_coord.h`和`/usr/local/cuda/include/cublas_api.h`核对访问器与签名，修正同一隔离C006候选。矩阵数学、packed缓存、其他算子和门禁未变。此次是调用接口的构建错误，不意味着cuBLAS路线性能退化，也不能用于任何speedup。

按不可覆盖的运行身份，使用R014的新的build/log目录完成实际编译和配对；R013的source hash仍是失败构建版本的指纹，R014另存修复版本指纹。不追溯到C005性能记录。

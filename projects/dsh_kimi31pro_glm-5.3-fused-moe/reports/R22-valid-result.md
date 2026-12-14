# R22：将原参数值连续封装的有效小幅优化

## 已实际验收的结论

- **新的当前最佳**：完整原生六形状 roofline geomean **8.52%**（`peak_fraction=0.0852`，`RESULT: OK`）。此前当前best为R20的8.50%，这次微幅增幅约 **0.24%**。
- **完整原版 `check.py PASS`**，同一包覆盖全部六shape、三seed、原有数值压力。
- 本候选代码为 `candidates/r22/solution.py`；wrapper SHA256 **`60a7cd99a77523497bebc5d18b7d4c17129fab5ed666fba9efafdb59d9bb8fa6`**，实际 [`r22_cutlass_grouped.cu`](candidates/r22/r22_cutlass_grouped.cu) SHA256 **`bfd5716a60b337b15d7420086d3f6d2017ae19198f7366529f9dadd3e5d086e3`**。
- 目标**超过公开榜首11.30%仍未达到**。这是真正的小幅新最佳，不是已夺冠或任务结束证明。

## 与R20真正的区别

R22**未更换grouped GEMM tile、原始BF16权重、路由或者FP32归约**，仅改变两次真实CUTLASS GEMM调用所需参数的CPU→GPU准备方式。

R20每次调用创建**9组独立小参数复制**（coords＋a/b/c/d四组指针＋lda/ldb/ldc/ldd四组stride）。R22按当前调用一模一样的值：

1. 按原loop构造每expert `GemmCoord`、矩阵A/B/C/D pointer、row_offset以及leading dimensions；
2. 使用`memcpy`把**这些指针的内容（原始GPU地址值）**与ld写入同一个CPU staging buffer；
3. 以一次HtoD打包上传到一个新的GPU device allocation，通过base+byte-offset重解释成原本的坐标/指针/stride数组；
4. 将这个**覆盖can_implement、初始化、run生命周期**的连续buffer传给**未修改的**`G::Arguments`，然后依旧进行主矩阵计算和FP32 scatter。

它不复制CPU临时`std::vector`位置来作为GPU权重地址，也不依赖旧input/weights output浓key，不包含跳过某个expert或直接lookup成品的逻辑。**原params仍需当前真实输入重新构建**。

分支仍沿R20池选择：`16<T<=512`聚焦此grouped core；T1保留R12四warpweighted-down，大T/T1000继续R12稳定主路径，不泛化已经在其它shape失效的小M CUTLASS。

## 实际全六形状原生结果

| Token | 原生ms（15 trial median） | TFLOPS | shape peak_fraction |
| ---: | ---: | ---: | ---: |
| 4096 | 12.681696 | 146.307 | 0.2926 |
| 4127 | 12.632608 | 147.988 | 0.2960 |
| 1 | 0.382112 | 1.185 | 0.0024 |
| 8192 | 18.173792 | 204.187 | 0.4084 |
| 512 | 9.228416 | 25.132 | 0.0503 |
| 1000 | 9.985760 | 45.363 | 0.0907 |

**全局：0.0852 = 8.52%，RESULT: OK**（见 `runs/r22/benchmark.log`）。
全检路径：`runs/r22/check-pass.log`，其中包含 `sidecars=1` 和 `cuda_language: ok framework=cutlass evidence=global_kernel,cutlass_cpp`。

## 同频与存在性证据

- `runs/r22/paired.json` 的T512发育A/B将**当前R20**对比**R22**，三次有效对为约 **9.392–9.403ms → 9.206–9.212ms**，约快**2%**；**不是**用data layer改写R20_native全局分。原始同频标准为双方开始、结束SM/MEM都相同，**另有1次不匹配频率样本被保留拒绝**。
- `runs/r22/paired.json` 中源hash作为比较材料对应实际candidate，而同一个包的开发参考测试FD321 **T=1/129/512/1000均bad=0**、最大误差不超过0.03125。**开发差分只是筛查**，`check.py`才是完整原合格证据。
- **没有任何锁频权限**：不能将自然SM/MEM读取说成已锁2400，不能凭不同频率或旧候选的既有PASS作性能提升证明。跨独立原六形状run的DVFS/cache变动也如实保留，**只因真正出现完整step score才称其周境具有新best**。

## 负例边界和下一步

- R21 16×128×64/3-stage的浅流水tile数值过差分，但在同一R20基线上 **T512略慢（约0.2%–0.5%）**，**不晋升**。见 [R21负例记录](r21-tile-not-promoted.md)。
- 没有把早先WMMA多expertowner算术未闭合、机械小M path或权重子集重布置的坏代捆数据**混入**现在这条最佳测点。
- **完成**条件是**完整收 集超11.30%**（配套原检/同协议时序），R22并没有达到；下一阶段应从已验收的新best出发，寻找**真实主kernel/内存调度或外围消耗**的实际下降，而不是再造一项只降低想象FLOPs的壳或者删除验证负担。

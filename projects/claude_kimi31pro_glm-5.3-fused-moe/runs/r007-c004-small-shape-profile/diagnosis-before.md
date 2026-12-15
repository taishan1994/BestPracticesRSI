# R007：C004小shape与原生SM120路线诊断（执行前）

## 固定基线与证据边界

R006已以完整54 combination correctness、9项独立audit和原始官方六档benchmark确认C004 `peak_fraction=0.0939`，但严格目标>0.1440仍未达到。生产/对照源C001保持，新优化从隔离C004分支，不修改官方reference/check/benchmark/shapes或计分规则。不查看或使用网站其他模型的kernel、trace、solution、transcript。

本轮先用`nsys`读取C004自身T=1/512/1000/8192的GPU时间线和launch形状，不把profile时间当官方分数，不使用失败的NCU硬件counter。性能实测计时仍保持物理GPU6 UUID、同等10 warmup、15 samples、L2 flush、交错AB/BA、至少3 rounds，并应用完整频率/事件括号门禁；不锁频。

## 待检验假设

1. **计算/调度**：现有C004仍为SM80模板实例，C004的`kInternalTranspose`把输出N=4096放置到较慢的维度要求下。若原生SM120 pointer-array grouped GEMM可在真实本地shape上提高TFLOP/s，则比已淘汰的uniform 64-token tile更值得验证。探索范围仅限本地CUTLASS C++文档、示例和头文件，不引入CuTe Python DSL、Triton或其他实现库。
2. **访存**：T=512/1000每专家行数远小于128，且几乎全体256 experts都非空，全体BF16权重约12.05GiB。公式带宽与权重流一致提示权重读取是重要候选瓶颈，但没有counter证明，不把padding或公式bytes作为实测利用率。
3. **启动/主机**：旧C001 T=1 GEMM仅占GPU活动的约0.37ms，CPU或D2H同步间隙约占span的0.07–0.08ms；这为专用小shape异步host path提供假设，但旧C001不能自动代表C004，本轮需新timeline。
4. **通信**：只使用一张GPU，没有多卡通信；路由D2H/host同步按启动路径分析，不虚构通信overlap。
5. **重叠/融合**：目前正常路径不claims kernel overlap。先测原生GEMM能否提高主要矩阵阶段，再决定是否需要skinny-M kernel或epilogue融合。

## 本地原生接口约束

SM120 collector确定后再建立独立C005；只需读取本地CUTLASS 4.3.5 grouped GEMM示例与device API。必须明确`ProblemShape`、ptr/stride数组、CUDA stream、workspace生命周期和can_implement结果。可变M的group绝不能使用含空组的非法M=0参数；同一次调用只有非空routed groups和shared，所有token–expert pair与shared均完整计算。packed权重只允许缓存派生布局，键和失效由当前`_version`/`_apply`/`load_state_dict`已验证规则维护。

离线路线若编译或正确性失败，保留日志，不能把静态模板选择误说成已完成SM120加速。若候选局部nominal通过，先与C004做相同实际频率配对，再决定是否完整54+audit+官方六档。若T=8192改善，另外安排大shape同频配对，不能用两次独立官评/ratio简单相乘推导。

本轮使用`knowledge/methodologies/ako-agentic-kernel-optimization.md`中候选隔离、固定测量协议和实际执行路径核验方法，只登记一次方法使用；不新增未实际应用的知识计数。

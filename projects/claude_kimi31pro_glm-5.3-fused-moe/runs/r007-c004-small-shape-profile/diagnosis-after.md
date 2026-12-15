# R007：C004 GPU时间线及下一候选边界

## 产物完整性与测量口径

物理GPU6 UUID mask下，用`profile_moe.py`对隔离C004执行T=1/512/1000/8192，seed42，10 warmup，每档3次L2 flush及forward。`nsys.log`显示Capture range start/end和`timeline.nsys-rep`生成完成，`nsys stats --force-export`随后成功导出CUDA GPU CSV；共有12个由L2 flush分隔的forward区间，与4档×3次一致。

后台任务最终以exit 143结束，脚本最后的`profile.json`没有写盘，因此本轮没有可用的profile前后频率括号或tool metadata JSON。不把采集工具终止解释为CUDA结果失败，不把profile gap当官方事件计时，也不补造profile before/after频率。已从实际CSV生成`breakdown.json`，按每个L2 flush后的首个调用至同forward最后活动界定，合并18个H2D metadata拷贝。CSV有实际kernel名字、起止、grid/block/reg/shared memory；没有硬件counter。

## C004实际GPU阶段

表中是每档3次profile逐kernel时间的median。`span`是该forward首个到最后GPU活动的诊断范围，**不是**官方CUDA-event中的端到端时间。

| T | span ms | gate/up GEMM ms | down GEMM ms | span减去两段GEMM ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.467785 | 0.264005 | 0.105890 | 0.097890 |
| 512 | 8.878855 | 5.804718 | 2.925207 | 0.148930 |
| 1000 | 9.061611 | 5.848942 | 2.980632 | 0.232037 |
| 8192 | 13.673698 | 7.840948 | 4.130926 | 1.701824 |

T=1中单段GEMM的GPU活动约0.3699ms，但span另含可观测的host/launch空隙约75–79 us（稳态两次）；与旧C001 profile中的0.370887ms非常接近。五类packed cache和R006官方正确性已经确认packed semantics正确，但这些时间线不支持“小M GEMM已从cuBLAS显著提效”的解释。

T=512/1000的gate/up约5.80/5.85ms、down约2.93/2.98ms，几乎同长，与每专家每forward读取的BF16 gate/up约2:1权重比例一致。总全体routed+shared权重约12.046875GiB，输入T并不减少大多数专家被访问的权重量。官方换算`gbps`在这里只是公式值，没有DRAM counter，无法给出实际sector/MBU或利用率。

T=8192两段GEMM合计11.971874ms；除这两段外的span约1.70ms，包括gather约0.5135ms、SiLU约0.6229ms、combine约0.4926ms，其余为计数、D2H、启动及gap。故大形状既看GEMM调度/重复权重，也不能忽略激活与scatter。其时间低于R006官方同一档median 14.173536ms，但profile seed为42、官方为2026，且本轮没有同频括号，**不能**据此认定官方运行退化或获得profile speedup。

## 五向结论

- **调度/计算**：现有实例仍是`Sm80` grouped tensor-op（SM120目标能编译该模板，不等价于原生SM120 builder）。读取本地CUTLASS `sm120_mma_builder.inl`发现普通dense builder静态限定F8/F6/F4，另外明确不支持ptr-array kernel。因此不使用FP8、不降低BF16输入权重精度的前提下，“原生SM120 BF16 grouped替换”不是当前已成立候选。未把源码筛查写成GPU性能结果。
- **访存**：小/中shape的GEMM主导和全体专家权重读取下，低M padding变小并不自动改善DRAM约束。旧uniform 64 token tile已退化，不重新组合当前候选。
- **启动/主机**：T=1的约75us gap值得异步host metadata或合并调用验证，但其全分fraction极小，先保住全模型正确性、不可只盯相对gap。
- **通信**：没有跨卡通信，route D2H只在启动/host分析中。
- **重叠/融合**：T=8192的gather/SiLU/combine已经为显著非GEMM阶段，可考虑epilogue融合，但先验证单一tile配置对主要GEMM的方向。

## 可反驳的下一步

从已完整通过官方门禁的C004复制独立C005，**只把**threadblock shape从128×128×32改为128×256×32。warp shape仍为64×64×32，stages仍为4，weight packing、route/scatter/silu/combine、数学精度及官方evaluator均不改。对于长序列，每expert约256 token，假设较大token输出tile可以减少跨token tile的权重复用机会损失；但N=256也可能对尾部/小expert产生额外无效工作，T=512的对照用来反驳这个外推，不以静态padding数提前宣称收益。

直接C004/C005先测T=8192和T=512，双方nominal通过后保留10 warmup×15 samples×3 rounds AB/BA全部样本；仅所有before/after `(SM,memory,event state)`完全一致的round参与speedup。若T=8192方向不一致或出现频率变化，保留raw结果，不晋级，不改变官方代码。

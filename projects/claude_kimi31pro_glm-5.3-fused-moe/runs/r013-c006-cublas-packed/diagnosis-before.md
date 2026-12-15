# R013：C006 packed cuBLAS grouped候选（运行前）

## 来源和唯一变化

C005的128×256×32 tile在同一C004基线上长序列一致退化，已淘汰。C006重新从已完整官方通过的C004隔离，不沿用C005。唯一执行路径变化是：两段CUTLASS grouped tensor-op GEMM改为`cublasGemmGroupedBatchedEx`，直接读C004已有持久packed `[E,K,M]` BF16权重。

矩阵语义明确为`A=N`、`B=T`、`D=αAB`：A为`[M=4096,K]` ColumnMajor（底层packed `[K,M]`），每个激活底层为`[token,K]`，用B transposed表示`[K,token]`，D用leading dimension 4096写回原来的`[token,4096]`。所以不是把旧C001调用参数直接套用，而是同一packed值布局的不同库实现。`CUBLAS_COMPUTE_32F`及BF16输入输出保持。

路由计数/同步、gather/scatter、SiLU、combine、packed cache invalidation、metadata和workspace、10 warmup等不变。未使用其他模型或线上trace，没有降低FP8精度、修改reference或官方计时。

## 瓶颈到假设

R007中T=512/1000 GEMM之和约8.73/8.83ms，占绝大部分GPU时间；T=8192两段GEMM约11.97ms，另有约1.70ms其他活动/gap。C005证明单纯扩大token tile为256不解决问题。现在检验cuBLAS在相同packed输入与相同其他操作下能否提供比固定CUTLASS实例更好的中大型group GEMM调度。小M的T=1只作为正确性/运行回归观察，不将毫秒级单值当收益。

## 五向边界

- **调度**：替换两段grouped GEMM实现，其他launch顺序保持；cuBLAS内部具体kernel选择由库执行，profile后才可确认。
- **计算**：保留原计算量与BF16/FP32精度，通过官方正确性容差核验，不能通过数值捷径得分。
- **访存**：packed权重两实现相同；没有实际bytes/sector counter，不预设MBU改善。
- **通信**：单GPU，无跨卡；两块H2D pointer/metadata与route-count D2H暂保持以单因素比较。
- **重叠/融合**：本轮无新stream、async metadata、fusion或graph。

## 验证和停止条件

`compare_moe.py`同进程加载C004/C006并严格加载同一个reference state_dict。shape顺序T=8192/1000/512/1，seed2026，每档双方10 warmup、15 samples×3 rounds，按轮次和样本奇偶交错AB/BA，每样本128MiB L2 flush。每call前后使用物理GPU6监视SM/memory/event reason，仅整轮全部相等的状态用于speedup。无锁频、不提升工具权限。

若数值失败立即停止，保留compile/log，不生成性能横幅。若主要shape没有一致正收益，保留负结果并淘汰；若有，也须先扩展到其他shape/变体，不因局部指标直接晋级。完整54组、9/9 audit、未修改官方六档计时和分数登记是另一道门禁，局部speedup不等于`peak_fraction`。

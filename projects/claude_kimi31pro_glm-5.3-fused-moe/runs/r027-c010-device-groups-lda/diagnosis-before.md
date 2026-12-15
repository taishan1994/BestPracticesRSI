# R027预诊断：从C009未对齐读取到C010的lda修复

## 原始证据

R025的C008独立T=4096、seed2026 nominal通过，max_abs 0.03125。相同shape的C009独立首次forward返回CUTLASS status 7。独立的逐kernel同步prototype确认count_routes、prepare_metadata、gather_scatter、prepare_groups<false>通过，第一段grouped GEMM进入失败路径。`compute-sanitizer --tool memcheck --error-exitcode=99`在真实GPU6执行，原始日志exit 99，报告第一段`grouped_gemm<false>`中`Invalid __global__ read of size 16 bytes`，地址以`...22`、`...32`、`...42`结尾，位于权重所在8589934592字节分配内。

C008 `moe_fused_silu.cu:417-424,431-453`的`add_group(4096,m,...)`把外层m=4096用于problem第一维及`host_lda[count]`；专家count仅用于problem第二维。C009设备实现改为局部`m=counts[e]`（shared为T）后写`workspace.lda[e]=m`，这与packed权重`[K,4096]`所表达的固定ColumnMajor leading dimension 4096不一致。`FusedFirstGemmKernel`的transposed operand映射不会把权重stride改为token count。count不整除8时16-byte向量访问地址可不整除16，即使计算上仍留在权重分配内也不合法。

## 单变量修复与反证条件

新C010从C009完整复制，只将`workspace.lda[e]`恢复为4096；problem N继续使用每个专家的route count，其余第二维度、输入偏移、输出half-width、第二段K=2048、权重交错和SiLU计算均不变。C009及C008冻结源码不改。采用C008/C009以外的独立扩展名与构建目录。

先在单进程隔离脚本中覆盖首尾空专家/单路由的T=1、非整除route count、T=17/512/1000/4096/8192 nominal，重复forward并显式同步。T=1 memcheck可直接检验原错误地址，同时检查其他global访问；不传速度或跳过正确性并不代表修复成立。若出现nominal错误、新的内存故障或gate/up映射错误，否定该修复完整性。

## 后续严格门禁

通过local nominal及memcheck后，使用独立build/baseline及build/candidate比较C008/C010，官方六shape、同reference、10 warmup、15 samples、128MiB L2 flush、AB/BA和每shape 5轮。仅所有pre/post SM、mem、event reasons一致的轮次可计算speedup；NVML括号不是锁频或连续同频证明。若无一致收益，不进入完整官评。

全部通过也不能外推到目标的1.5倍差距。本方向只针对host/metadata；FP8仍执行独立R026数值模拟，不将修复错误产生的任何速度变化与FP8混称。没有NCU occupancy或DRAM counter，单卡无跨卡通信，overlap保持同stream依赖链。

本轮读取本机CUTLASS源码用于核对transposed mapping，不使用其他项目或网站已有模型trace。最小修复和验证依据都是R025真实内存错误及当前父候选。

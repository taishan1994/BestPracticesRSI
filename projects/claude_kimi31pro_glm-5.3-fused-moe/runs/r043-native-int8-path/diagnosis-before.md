# R043 预登记：原生 INT8 高位/残差双 GEMM 的数值与吞吐前置门禁

## 为什么不是继续 R041/R042

R041 同一 warp 串行 decode，R042 独立 producer/consumer、4-stage smem；两者的 fused
rb3 GEMM 在正确的聚合堆叠配置上分别比 BF16 控制慢 1.989 和 3.1906 倍。R042 已按原
门禁结束 rb3 的 BF16 GEMM 内联逐元素反量化调整。

本轮不是继续微调其 tile、stage 或 warp 配比。新的待检验结构是：权重的高位与
3-bit residual 分别作为**整数张量核操作数**，整数部分以原生 S8→S32 MMA 处理，
每个128-K block再乘对应的 scale；残差码不在 BF16 mainloop 中逐元素加回。
activations 则必须在每个 input K-block 单独量化为 S8。它与 R026 双 operand E4M3
浮点表示不是同一数值格式，也没有继承其失败或通过结论。

## 已有证据与硬约束

- R035/R036：`W1 INT8+rb3 / W2 INT8-high / shared BF16` 的逻辑字节约
  1.284047 B/weight，通过原固定数值模拟完整54组合；这只是模拟数值结果，不是
  native 54、candidate 或官方成绩。
- R035 使用与R031一致的1.493611 TB/s流式读带宽估计，W1_rb3/W2_high在T8192
  达到0.826 fraction的纯roofline几何均值上限约0.16754，按各shape理想上限90%
  约0.151。这是上限估算，不是本方案可达速度。
- C010官方最佳仍0.0967。六档官方event medians为10.334880、10.340640、
  0.415424、13.702080、8.807968、8.934176 ms；T8192为270.824 TF/s、
  fraction=0.541648。不得把可达约0.151的roofline当本轮结果。
- SM120 CUTLASS 2.x存在 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`。
  本次需从实际构建对象验证而非由模板名推断指令，记录REG/STACK/smem并测吞吐。
- 时间预算估算不能只算权重字节：若高位与残差各做一次整数GEMM，总整数运算
  约为BF16的两倍。为不使当前T8192的MFU变差，INT8聚合测得吞吐至少需达
  `2 × 270.824 = 541.648 TOPS`；per-block缩放、输出转换和调度只会再添成本。

## H13：activation W8A8 数值预检

不修改冻结的 R030/R032/R035 driver。新增独立driver，权重复用R030编码、shared
保持精确BF16、W1 rb3/W2 high不变。在每个GEMM之前对 route input 按
`[token, ceil(K/128), 128]` 做对称INT8量化：scale=最大绝对值/127，zero block的
scale=1，decode为 `q * scale`；输入K=4096/2048均能整除128。先在FP32矩阵乘中
使用decode后的activation，权重数学与R035完全相同，以**隔离activation与不同
S8 MMA rounding的误差**；这不是native rounding的正确性证明。

- 主模式：W1/W2都经过上述A8量化。
- 诊断隔离：W1 A8/W2 原BF16 input，以及W1原BF16 input/W2 A8。用于确认哪些
  GEMM容许A8，不把单独模式通过当主模式通过。
- 固定 `large_hidden`，T=512/1000/4096/8192 × seeds 42/123/456，共12条主模式、
  36条总记录。输入缩放和原始 `atol=1.5,rtol=0.05` 不改。每case所有expert与
  shared均执行真实FP32矩阵乘，不抽样通道、不删输出元素。
- **H13通过条件：主模式12/12均通过**。任一失败即停止双S8路径，不构建其native
  MoE candidate。隔离记录用于解释，不反过来放宽此门禁。
- 若H13通过，仍必须验证native每个K128 block的INT32 partial→FP32 rescale和后续
  BF16 round-trip；不能把当前造成BF16 quantize-input的模拟称作native正确性。

## H14：原生S8 tensor-core小形状正确性与聚合吞吐

实例化CUTLASS 4.3.5 `DefaultGemmGrouped` 的S8 A/B→S32 accumulator路径，
目标SM120、真实GPU6 UUID，初始单group。采用相对目标M/N/K支持的block tile
（从128×128×64、warp64×64×64、instruction16×8×32开始）；这不是R042的Bf16
producer/decode路线。

- H14a：M=N=K=128的小整数case，输出采用INT32，和整数参考逐位相等；值域确保
  无INT32溢出。失败停止，不进入timing，不换算容差。
- H14b：在固定M=N=K=4096（或编译/支持的同工作量较大shape）测原生S8 GEMM的
  INT32输出，5 warmup +15 samples、128MiB L2 flush、CUDA event median、AB/BA
  五轮并记录每轮SM/mem clock。有效配对≥3/5才计算S8与BF16同layout控制的比值。
  以相同CUTLASS grouped调度/主要tile形状的BF16→FP32/BF16输出作为实现对照，
  不把不同输出类型造成的流量差隐藏起来。
- **H14通过条件：有效轮至少3/5，原生S8中位吞吐≥541.648 TOPS**，且同协议BF16
  控制、输出/额外scale开销均被列出。若S8低于门限，停止高位+残差双整数GEMM，
  不继续写grouped MoE。仅理论峰值或SASS指令出现都不能替代测量。
- 对同一计时对象执行cuobjdump资源与目标opcode检查，保存构建hash。SASS解析
  与动态吞吐不同，不能仅凭静态IMMA条数推断时间。

## 晋级和停止

只有H13与H14都通过，才允许下一轮预登记 native W1高位+残差/W2高位的blockwise
scale组合、真实grouped语义和54/audit门禁。本轮不提供candidate、不运行官方
benchmark、不写official peak_fraction点。

若任一硬门禁失败，本轮保留原始报告和证据，写明具体关闭范围；不宣称所有低精度
路线或所有fused-MoE架构都不可行。不得通过修改reference、官方check/benchmark、
减少路由、跳过shared或把宿主预处理计入计时来规避结果。

# R044 预登记：T=1 真实 packed-BF16 GEMV，不改通用 GEMM/量化

## 与失败路线的区别

R042的rb3 GEMM内联decode与R043的activation INT8均按各自门禁结束。本轮不同时延续
这两条假设，也不通过tile、stage或activation scale微调来复活它们。保留C010的真实BF16
权重和activation，只针对官方六个shape中的T=1设计N=1专用计算：直接读取动态expert_ids
的8个routed expert及shared expert，W1计算4096列、逐gate/up BF16 round-trip后FP32
SiLU*up，W2计算全部4096列，最终shared先加、再按8条routed权重的原顺序FP32 combine。
没有减少top-k、删除shared、任何权重/activation量化、输入答案缓存或预计算中间结果。

历史R001的Nsight Systems显示T=1两段grouped GEMM合计约0.37ms；C010官方六档中T=1为
0.415424ms、1.090 TF/s。此前只有通用tile、cublas、交织epilogue及device metadata实验，
未测试真实的单warp N=1 packed [K,M] GEMV。C010的两段GEMM是主要目标，非GEMM并非
此次要先扩大的范围。

## 工作量、物理上限与目标边界

T=1有8条routed route与一条shared route，均实际计算W1/W2。选中BF16权重逻辑字节为：
`9 × (4096×4096 + 2048×4096) × 2 = 452,984,832 B`。这不是全部256个expert的权重字节，
而是本输入真实top-k命中的8个expert加shared，和reference一样不计算未选expert。使用R031
实测流式带宽1493.611112 GB/s，仅作逻辑字节上限对照，floor约0.3033ms；并不保证GEMV能
达到该带宽，不是DRAM计数器或本轮成绩。

目标C010 forward中位数0.415424ms来自旧官方完整六档，不作为本批的配对事件测量。本轮必须
在相同inputs/packed tensors、相同物理GPU上重测C010/GEMV，不能拿旧官方值直接计算新配对收益。
即使T=1改进1.3倍，对六档GM的直接贡献也只有约1.3的1/6次方；它本身不足以严格超过0.1440。

## H16a：实际正确性先于性能

- 冻结C010 `reference.py`、`solution.py`与`moe_fused_silu.cu`不改。probe extension只实现
  上述T=1路径，后的候选晋级必须另复制源并完整执行所有shape与实际输入。
- T=1，seed42/123/456，nominal/small_hidden/large_hidden。加载真实reference权重，C010
  以strict state_dict接收同一权重。输入缩放、原atol/rtol从metadata/numeric_stress读取。
- 记录C010/reference与GEMV/reference共18条记录；GEMV九条须全部通过且所有输出finite才计时。
  C010自身若有失败也不能被算成可接受的baseline。任一GEMV失败停止，不改容差跑性能。
- 不使用bitwise作为不同归约顺序的强制门槛，但必须显式记录max_abs、官方excess/bad elements与
  实际allclose结果。模拟、编译或finite不等于通过。

## H16b：同布局、配对频率协议

- 物理UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36；launcher --env在CUDA import前
  mask一设备。单独GEMV build目录，C010独立基线构建，保留hash和资源审计；任何编译失败不
  被解读为性能退化。
- C010和probe使用同一组packed BF16 tensors、seed2026 weights/inputs、T=1。每个实现
  10 warmup+15 samples；每个sample前128MiB L2 flush，前后CUDA event，sample median。
- AB/BA交错五轮，每轮前后查询SM/mem clocks，只有完全equal的轮计入；有效配对≥3/5。
  不申报锁频、不跨频率窗口配对、不把原始样本min当median。
- **H16b通过须同时满足：GEMV/C010事件时间比≤0.90，且GEMV中位数≤0.350ms。**
  后者约保持高流式带宽要求，防止在baseline异常变慢时靠比值假晋级。报告同时给出两轮原始
  clocks、每轮/每sample事件时间、选中权重的逻辑字节/s与带宽上限说明。

## 晋级和停止

只有H16a与H16b都满足，才允许另轮复制一个T=1 dispatch到C010其他shape，跑native 54、
memcheck、独立source、9audit和原始六shape benchmark。本轮不写候选分数或trajectory点。

若速度门禁失败，记录真实比值/资源和五向瓶颈，不继续通过只改通用T>1配置来补偿。若正确性
失败，定位真实实现问题后可修错，但修错后的任何速度结果仍需新报告与完整门禁。不得修改官方
correctness/benchmark，不跳过真实weight/output计算，不把这次单shape探针称为完整MoE增益。

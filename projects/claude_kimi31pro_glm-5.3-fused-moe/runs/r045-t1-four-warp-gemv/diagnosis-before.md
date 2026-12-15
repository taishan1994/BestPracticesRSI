# R045 预登记：T=1 packed-BF16、四个独立warp的N=1 GEMV

## 失败基线与要改变的技术假设

R044的 `probe-v6.json` 已证明单warp/lane8实现语义正确：18条真实T=1数值记录全部通过，
但有效同频配对4/5下GEMV median 0.8217599987983704ms，C010为0.4188160002231598ms，
时间比1.9621026855719645。它既没有通过0.90比值门禁，也没有通过0.350ms绝对门禁，已关闭，
不是C011或官方分数。R044资源证据W1/W2分别42/43 registers、LOCAL=0。

本轮不再只延续该单warp标量流水。保留C010 packed [K,M] BF16权重与输入，每个原始256输出
block改为四个彼此独立的32-thread warp；每lane四个相邻M输出、四个FP32 accumulator。
没有跨warp reduction，不改变FP32 dot-product数学，不使用或不复活R043的activation INT8
及R042的rb3 fused-dequant。W1真实gate/up解交织、两项BF16 round-trip、FP32 SiLU*up、
W2 BF16 down、shared先加和八条routed权重的FP32 combine全部保持。动态读取8个expert IDs
及shared，计算所有9条route的真实权重，不跳top-k、shared、GEMM、输出或修改输入。

假设是：在权重逻辑字节量不变的前提下，增加独立warp数并减短每lane的K方向标量依赖，
可以让M方向加载与FP32流水重叠得更好。R044的0.551TB/s只是逻辑比值，本轮没有先验
DRAM counter证明它必为带宽瓶颈；若新实现仍失败，不用此假设宣称硬件上限或return收益。

## H17a：新对象的真实九组合数值门禁

- 新CUDA源、独立extension build和独立C010基线build；R044源/报告不改，官方reference、
  C010、correctness/numeric_stress/benchmark及R030/R032/R035均不改。
- 实际T=1，seed42/123/456 × nominal/small_hidden/large_hidden，每次记录C010/reference
  及新GEMV/reference，共18条。所有GEMV九条和C010九条必须通过且finite，然后才允许性能。
- 使用原input scale、metadata/numeric_stress和tolerance_for_dtype，记录有效atol/rtol、
  max_abs、excess、bad elements以及实际allclose消息。任一指定record失败即停止，不跑性能；
  实现bug可在定位后修正，但新源必须重新生成新报告并重新执行18条。
- 保留cuda/driver/object/SO/resource hashes，单元测试通过不是H17a、编译成功不是性能。

## H17b：同输入、同packed权重和同频配对

- 实体GPU为GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36。通过run_logged.py的 `--env`
  在CUDA导入前mask并验证一个设备，不将logical 0当作实体编号，不申报锁频。
- seed2026生成同一次C010 baseline权重和packed tensors、inputs；C010与新GEMV共享相同
  packed BF16 tensors，比较同一真实forward workspace分配与实际执行链。
- 每个实现每轮10 warmup+15 samples，每个sample前128MiB L2 flush，CUDA event median。
  AB/BA共五轮，round前后同时查询SM/mem clock，只有两组clock全部equal才视该轮有效；
  保留150个逐sample事件时间，不选best/min，不跨频率窗口补造配对。
- **至少3/5个有效配对，有效轮逐轮median聚合后的GEMV/C010≤0.90，且GEMV≤0.350ms，
  两项都满足才算H17b通过。** 不把R044的单次时间混入新候选，也不改变旧预注册门限。
- 同时报告逻辑选中权重452,984,832 B / GEMV median，仅作物理上限对照。
  R044报告里的流式参考字段约为1493.611112，原diagnosis沿用GB/s；floor约0.3033ms，
  但字段历史命名含GiB/s歧义，保留原始记录且不重新包装为官方带宽或成绩。

## 晋级、关闭与目标边界

H17a/H17b全部通过，才允许下一轮将其复制为仅T=1 dispatch到C010，其他shape原行为不变，
T=1 workspace取原C010 layout和GEMV需求的最大值，参数identity/version缓存语义保持。
候选仍须54 correctness、memcheck、9audit、独立source/build和原始官方六shape。
任一数值或速度门禁失败则本轮没有C011、official score或trajectory点，并把失败具体范围和
未测部分写清。即便T=1晋级，也只能争取单shape改善，不能单独证明最终0.1440/0.1500可达；
官方最佳仍是C010 0.0967。无commit/push，不使用其他模型或网站的优化trace。

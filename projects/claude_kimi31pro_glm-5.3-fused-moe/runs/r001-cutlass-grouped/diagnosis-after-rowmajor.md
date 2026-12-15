# C002 RowMajor A 修复后的诊断

## 范围与证据链

- C001 生产/官方基线未修改；C002 是隔离候选 `01_glm52_fused_moe_c002`。
- C002 原始全 ColumnMajor 版本 T=1 nominal 失败后，唯一内核数学修改是将 CUTLASS A 从 ColumnMajor 改为 RowMajor。B/C 保持 ColumnMajor，`lda=ldb=k`、`ldc=ldd=m=4096` 不变。
- 新 `moe_mma.cu` SHA-256 `37571d09ae300d6b4d452b28d27d219eaefb515863f682f607b514560d94dec5`；wrapper SHA-256 `6a7a27a2a078467b20d173af8ed5a620ac88dde5ebfdecf5064ee8155c3f3251`。
- `local-t1-rowmajor/compare.log` 和 `compare.json` 是生产 `-O3` 扩展的实际 GPU6 结果，不同于错误布局的 `local-t1/`。局部 diagnostic reference 在 GPU 初始化，两个模型严格加载同一 state_dict；未改官方 CPU reference gate。

## 已完成的局部数值检查

T=1，seed 2026，官方 nominal BF16 `atol=0.08, rtol=0.08`：

| 模型 | 结果 | max_abs | (abs - atol - rtol*abs(expected)) 最大值 |
| --- | --- | ---: | ---: |
| C001 | 通过 | 0.015625 | -0.0741906687617302 |
| C002 RowMajor A | 通过 | 0.015625 | -0.0741906687617302 |

这只修复并验证了当前 T=1 nominal 组合；它不是 54 组合 stress、独立 audit 或完整官方 gate 的替代品。

## 首轮配对观察，不作为确认

T=1、10 warmup、每轮两个样本、AB/BA、每调用前 128 MiB L2 flush、CUDA event：

- 仅有的 1 轮所有调用前后为 SM 2422 MHz、memory 12481 MHz，throttle reason `0x0`；没有锁频。
- C001 原始样本为 0.5209599733、0.6544640064 ms，中位数 0.5877119899 ms。
- C002 原始样本为 0.6286720037、0.6869440079 ms，中位数 0.6578080058 ms。
- 此轮 `speedup_candidate=0.893440`，即候选中位时间比基线多约 11.93%；两点波动大，只足以外发下一轮筛选，不能称作稳定退化或正式性能分数。

下一轮独立保存于 `paired-t1-t512-t1000/`，配置为 T=1/512/1000、15 samples、3 rounds、10 warmup。每轮要求所有调用有同一实际 SM/memory 频率且无新 throttle；不满足的轮次只保留原始结果，不产生可晋级 speedup。

## 布局修复依据

原始权重 contiguous `[M,K]` row-major，输入 contiguous `[N,K]` row-major，输出 contiguous `[N,M]` row-major。CUTLASS 索引定义是 RowMajor `row*ld+col`，ColumnMajor `col*ld+row`。所以 A 必须表示 `[M,K]` RowMajor；B 表示 `[K,N]` ColumnMajor，C/D 表示 `[M,N]` ColumnMajor。

修复后，ColumnMajor C 仍令 `DefaultGemmGrouped` 走内部转置路径，内部 GEMM 的 M 是真实 token 数，N=4096；不是把外部固定 m=4096 当作可分 small-M 轴。`moe_mma.cu` 来源是本项目独立候选和本地 CUTLASS 头文件，不来自其他模型优化 trace。

## 五向瓶颈闭环

| 方向 | 新观测 | 竞争解释与限制 | 下一步 |
| --- | --- | --- | --- |
| 调度 | C002 内部为 token × 4096 输出通道，TB 128×128×32，持久化 device-only group visitor；小 token 尾部仍有 tile padding。 | 静态 tile 数不是实际占用或性能。现有 host compressed groups 仍依赖 counts D2H。 | T=1/512/1000 同频筛选；必要时隔离更小 TB_M 候选。 |
| 计算 | T=1 nominal 新实现数值通过，完整真实 routed/shared 数学未删减，FP32 accumulator。 | 不将模板中的 tile padding 比例称为实测 Tensor Core 利用率。 | 比较小 shape 与较大 shape，避免只优化一个 T。 |
| 访存 | 权重、输出、activations 的原始物理布局现已匹配，gate/down 仍读取实际非空专家权重。 | 尚没有 C002 NCU sector/DRAM 证据；不从静态布局推导带宽收益。 | 若候选有真实信号，再 profile 对应形状的有效时间线。 |
| 通信 | 仍是 1 KiB counts D2H + stream sync，再生成 host descriptors。没有跨 GPU 通信。 | 本地 CUTLASS device visitor 本身不要求 host problem sizes，但当前实现的压缩、offsets、sufficient() 仍要求 host counts。 | all-257/GPU descriptor 仅是后续独立候选，不能预告收益。 |
| 重叠 | 依赖链仍在同一 stream；没有借旁路 stream 改变官方计时范围。 | 单次 tiny T 的 host/launch 抖动可能污染短样本。 | AB/BA、多轮和同频筛选；不通过短轮廓分配整块 host 时间。 |

## 本地 CUTLASS 源码审查边界

- `kDeviceOnly` 的 visitor 对 N=0 可贡献零 tile，并在非空 problem 被选择后才取指针；但这本身不会消除当前实现的 host offsets/D2H。
- 当前 shared group 保证正常 T>0 至少一个非空问题；全部零 tile 不可据此宣称安全运行。
- `sufficient(host_problems,count)` 是 CPU host 扫描，不能把 GPU descriptor 指针交给它。
- TB_M 若从 128 减到 64，实际减少的是转置后的 token 维 padding；tile 数、权重重复读取与 occupancy 的副作用都可能抵消收益，必须实际编译和测量。

## 当前决策

- 接受 RowMajor A 作为 *进入局部配对筛选的正确性修复*，不接受为已确认性能优化，也不替换生产 C001。
- 错误布局版本保持失败记录；不以本记录覆盖旧轮次。
- 只有完整局部三轮同频证据支持候选，才进行未修改的官方完整 correctness、独立 audit 和六-shape benchmark。若小 shape 无改善，则保留下一轮 diagnostics，按证据评估更小 token tile。
- 当前官方六档最佳仍为 C001 的 **0.0908**；严格目标 >0.1440 与强目标 0.1500 均尚未达成。

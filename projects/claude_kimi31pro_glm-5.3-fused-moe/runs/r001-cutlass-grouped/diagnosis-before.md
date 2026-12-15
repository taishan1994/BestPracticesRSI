# C002 优化前诊断：CUTLASS grouped tensor-op

## 父候选与已有证据

- 父候选 C001 是逐专家真实 M、257 组 cuBLAS BF16 grouped GEMM。T=1 与 T=512 的 seed42 nominal 局部正确性通过；尚未得到全量 correctness、独立 audit 或正式六-shape 性能。
- C001 每次 forward 都有 route-count D2H 和 stream synchronize，该成本不可隐藏。还无法在没有六-shape profile 的情况下把主瓶颈归为某一个 CUDA kernel。
- 本候选不改变官方 reference、shape 顺序、输入生成、计时、L2 flush、样本数、容差或评分。

## 五向诊断

| 方向 | 观测与假设边界 |
| --- | --- |
| 调度 | C001 的 256 routed + 1 shared group 都由同一 cuBLAS 调用处理，group_size=1；尚未测得其每专家 tile 利用率和 SM 占用。C002 拟以 CUTLASS persistent grouped scheduler 组织 tile。 |
| 计算 | BF16 输入/权重，FP32 GEMM 累加；没有任何跳过真实 token-expert pair 的设计。CUTLASS SM80 tensor-op 指令能否兼容当前 sm_120 并以预期效率执行，仍需编译和实际运行验证。 |
| 访存 | 权重按专家分组连续读取，相同专家的 token 在同一 tile 内复用权重。不预先宣称带宽改善；tile 尾部的无效 M/N 以及可能重复的权重读取需要 profile 区分。 |
| 通信 | 仍用真实 expert-count D2H 来形成紧凑的 group 描述，保留同步开销，不把 host 元数据准备移出计时。无跨卡通信。 |
| 重叠 | 第一版全部依赖当前 PyTorch stream 的顺序依赖；没有隐藏的旁路 stream，也没有声称 GEMM 与路由/SiLU 重叠。 |

## 可反驳假设与实现差异

**假设：** 若 C001 的主要开销在 grouped GEMM tile 调度或小 M 低效计算，则 CUTLASS 的同一 tensor-op grouped kernel 和空专家压缩能降低六-shape 时延；若主要受不可消除的权重流量、D2H 同步或 C001 kernel 的高效实现约束，则不会提升，甚至退化。

- 只把真实 `count>0` 的 routed experts 放入 GEMM group，再附加单独的 shared group。
- 使用本地 `third_party/cutlass-4.3.5` 的 C++ grouped API，BF16 A/B/C，FP32 accumulator，128×128×32 tile 起始配置。
- 行主序激活/输出通过 column-major 数学交换映射到 CUTLASS；shared 与 routed 的全部路径仍分别执行 gate/up、SiLU-mul、down 和 FP32 combine。
- 扩展名、源文件和 build 目录与 C001 隔离；冻结清单改为发现实际 `.cu/.cuh`，而非硬编码文件名。

## 验证与淘汰标准

1. 先完成无 CUDA 模型执行的 nvcc CPU 编译检查，随后在 GPU6 空闲时进行 reference 对比的局部检查；任何阶段失败都保留原始日志。
2. 若局部通过，执行未改动的完整 `check.py` 和独立 route/state audit。state_dict 必须严格加载，旧输出保留、同址换值、新址同值、空/单/倾斜专家与尾块必须正确。
3. 六-shape 原始 `benchmark.py` 与 C001 分开保存；正式优胜必须同实际频率协议、相等预热、交错 A/B 且至少三轮一致。任何时钟变化或降频事件使相关轮次不可用于确认。
4. 只有官方六-shape `peak_fraction` 严格大于 0.1440，且完成所需确认，才能报告超过公开榜首；强目标为 0.1500。

## 当前状态

- 源码实现已写入隔离目录，但尚未进行 GPU 数值验证。
- 独立 `nvcc -std=c++17 -O0 --expt-relaxed-constexpr -DTORCH_EXTENSION_NAME=glm52_moe_c002 -gencode=arch=compute_120,code=sm_120 -c` 成功，对象文件时间戳为 2026-12-13T05:09:28Z，输入 `moe_mma.cu` SHA-256 为 `60b543922b93454af722670e20f4cb209d5063f00e405e6f63e35e193c6e0ead`；并不表示 PyTorch nightly `-O3` 构建或运行通过。
- SASS 捕获到 64 行 `HMMA.16816.F32.BF16`，CUTLASS grouped kernel 资源为 254 registers/thread。高寄存器数是需要 profile 的风险，不能仅凭静态统计判断性能。
- 没有使用 KernelBench 网站其他模型的 kernel、solution、transcript 或 trace；公开 0.1440 仅作为目标数值。

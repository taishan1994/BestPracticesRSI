# 本机CUTLASS：SM120 FP8 blockwise grouped接口可行性

**标签**：SM120 / FP8 E4M3 / blockwise scaling / variable-M grouped / 只读接口调查

这是对本机CUTLASS 4.3.5公开源码的只读调查，与BF16支持报告分开。没有编辑第三方文件、构建或执行GPU，也没有性能、内存安全或model-quality宣称。

## 已定位的实际类型选择

- 公开`examples/87_blackwell_geforce_gemm_blockwise/87c_blackwell_geforce_fp8_bf16_grouped_gemm_groupwise.cu:86,92-159`使用E4M3 A/B、FP32 accumulation/scales、BF16 row-major C/D、`128x128x128` tile、granularity `M=1,N=128,K=128`、`KernelScheduleSm120Blockwise`及`GroupProblemShape`。
- `include/cutlass/gemm/collective/builders/sm120_blockwise_mma_builder.inl:132-151,218-259`选择FP8 narrow-precision blockwise pointer-array路线。它与拒绝BF16的generic SM120 dense builder不是同一个模板。
- 具体mainloop是`include/cutlass/gemm/collective/sm120_mma_array_tma_blockwise_scaling.hpp`。`include/cutlass/gemm/dispatch_policy.hpp:1441-1452`、`include/cutlass/gemm/kernel/sm90_gemm_array_tma_warpspecialized_cooperative.hpp:65-155`和`include/cutlass/gemm/kernel/tile_scheduler.hpp:401-417`把SM120 policy映射到reuse SM90名字的grouped cooperative kernel及persistent group scheduler。示例注释中的CLC不应覆盖实际类型选择。

## shape、layout、device-only规则

1. A可按`[M,K]` RowMajor存token输入，B可按`[K,N]` ColumnMajor存weights（其内部N/K-layout strides为K/1），D按`[M,N]` RowMajor存输出；均符合`K-major`和指针数组接口。`87c:344-356`给出packed stride示例，`include/cutlass/epilogue/collective/builders/sm120_builder.inl:128-156`显示SM120 epilogue支持row/column-major C/D。
2. `sm120_mma_array_tma_blockwise_scaling.hpp:382-419`按每个host-visible组校验。M的最小粒度是1，N需被128整除，K需被tile K=128整除；没有规定各组M必须相同。partial-M/N scale loads在`:178-185,503-552`由runtime predicates处理，FP32 rescale在`:620-836`。这些是接口条件，不是本任务FP8误差合格证明。
3. SFA为每token/K128一个FP32 scale，SFB为每N128/K128一个FP32 scale。`include/cutlass/detail/blockwise_scale_layout.hpp:51-66,126-179`表明特定vec sizes是static，但M/N/K extents与non-unit strides是runtime。每组ptr与layout可从device arrays读取，见mainloop`:253-297,969-994`。
4. `group_array_problem_shape.hpp:54-81`允许`{groups, device_problem_shapes, nullptr}`，不需要host M mirror。`sm90_tile_scheduler_group.hpp:219-234`在无host mirror时使用SM-count persistent grid，实际device shape由`:249-280,287-433`读取。placeholders与descriptor workspace规则见mainloop`:304-380`。
5. 稳定array bases可在一次initialize后原地更新device pointers/strides/SFA/SFB layouts与M，再由后一次run读取。需要保持array bases、group count和lifetime合法；更改array base或group count需重建/更新参数。依据为adapter `gemm_universal_adapter.h:311-369`及前述per-group descriptor更新。不得给device实际M配置伪造的host mirror；无host shape时调用方负责合法alignment、N/K与metadata。
6. device scheduler在`:312-369`对M=0产生零tile并前进，kernel无效work返回见cooperative kernel`:588-601`。源码未由此证明zero-M的null指针、zero-size SFA分配或end-to-end安全；最初应给valid dummy pointers/metadata，并测试首中尾零组、全零组及超过32组。group count至少为1，且shape array有效。

## 最低GPU验证矩阵（尚未执行）

- 精确87c-derived instantiation，host-visible M={1,17,127,128,129,257}、N=4096，K={2048,4096}；比较block-scaled FP32 reference并明确BF16输出tolerance。
- `host_problem_shapes=nullptr`，真实设备生成异构shape、pointer/stride与SF layout；稳定bases二次更新后重新比较，包含>32组及零组。
- 单独核验full MoE的quantization、gate/up BF16 round-trip、原始54组及9项route/state audit，不把本文件和clamp dummy当正确性或性能证据。

如果后续实际应用这些接口事实，必须在所属experiment iteration的`knowledge_uses`记录本文件与用途；本文件创建本身不计使用次数。

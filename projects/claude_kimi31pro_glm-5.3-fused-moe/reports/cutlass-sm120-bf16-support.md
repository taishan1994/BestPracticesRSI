# 本机CUTLASS 4.3.5：SM120 BF16 grouped支持边界

**标签**：CUTLASS / SM120 / BF16 / grouped GEMM / 只读接口调查

调查仅限本机公开源码 `third_party/cutlass-4.3.5/`，未运行GPU、未使用其他模型或同名其他项目的优化trace。两份独立只读调查的结论一致：未找到可直接替换当前实现的SM120 BF16 grouped或pointer-array GEMM。此结论是公开接口和示例覆盖情况的边界，不是任何新实现的性能证明。

## 已核验的支持边界

1. `include/cutlass/gemm/collective/builders/sm120_mma_builder.inl:82-90,138-140` 对TMA warp-specialized builder要求F8/F6/F4 operand与K-major布局，并拒绝pointer-array kernel。一个group scheduler存在，不解除这些mainloop限制。
2. `include/cutlass/gemm/collective/builders/sm100_umma_builder.inl:101-149,169-198,270-325` 接受SM100 BF16 dense/grouped情形；实际`SM100_MMA_F16BF16_SS`见`include/cute/arch/mma_sm100_umma.hpp:83-121`，指令是tcgen05，不能当作SM120兼容。
3. `examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu:33-40,97-128,157-194` 是variable-problem SM120 grouped，但A/B是NVFP4和scale factors；C是FP16，D是FP4。
4. `examples/87_blackwell_geforce_gemm_blockwise/87c_blackwell_geforce_fp8_bf16_grouped_gemm_groupwise.cu:32-40,86-112,133-151` 的SM120 grouped A/B是FP8，C/D才是BF16；示例本身固定各组M/N/K，文件名不证明BF16 MMA输入或任意ragged问题。
5. `examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py:43-48,90-100,202-254,361-379,634-640,906-955` 有SM120 FP16/BF16 dense基础，FP32 accumulation，BF16通过warp `MmaF16BF16Op`。一个常规dense tensor/descriptor、persistent scheduler和统一K-trip count不等于grouped接口；仅设L=1也不是grouped。
6. `examples/python/CuTeDSL/blackwell/grouped_gemm.py:47-56,83-90,129-132,171-189` 的BF16 grouped示例明确是SM100。`include/cute/arch/mma_sm80.h:336-387` 是当前SM80风格的`mma.sync.aligned.m16n8k16...f32.bf16.bf16.f32`路径。

对本任务，最接近的已工作公共C++ grouped模板仍是SM80 2.x `GemmGrouped`，`128x128x32 / 64x64x32 / 16x8x16 / 4 stages / kDeviceOnly`结构也在`examples/24_gemm_grouped/gemm_grouped.cu:1512-1563`出现；该示例的A/B是FP16，注意不能由此宣称其BF16示例覆盖。

## 对候选决策的约束

- C009仅将grouped problem、指针和stride的生成移到设备端，保留SM80 2.x MMA及ragged专家接口。上述调查支持保留该主循环，不增加任何性能宣称。
- 自定义SM120 BF16 CuTe DSL grouped需要新写每组地址、边界、K-trip、descriptor及输出调度；不能只加tile-group map，不是已有支持的直接组合。
- 若研究FP8/FP4或量化，必须明确数据格式变化，并保持参考FP32行为对应的输出门禁；native FP8/FP4示例存在不等于该MoE问题能通过54组合与route/state audit。未完成实际correctness、稳态与同频配对前不晋级。

本文件是本地公开接口调查，不计作已有知识文档使用次数。当后续轮次实际使用本文件中的事实时，在该轮`knowledge_uses`登记对应路径和用途。

# R017：C008第一GEMM的SiLU-mul融合（运行前）

C005的larger token tile、C006的cuBLAS替换、C007的small warp均没有支持晋级的同频收益；C008以已完整通过54组合、9/9 audit和原始官评的C004为唯一父候选，不叠加它们的配置。C004的CUDA/solution hash分别为`ce526950d55fb54a16212c5b19dfbd8ea0d21b7b86f93a449159e1b05551c826`和`1fb8b5ba9f1e417947b37ff0d5f94f70864164008b60c4b95acb0c0ee0283511`，隔离复制后单独修改C008。

R007实测C004时间线在T=8192的span为13.673698 ms，两段GEMM合计11.971874 ms，SiLU约0.6229 ms，其余gather/combine/gap也存在。融合的依据不是只删除0.6229 ms kernel elapsed：C004把[rows,4096] gate/up写全局、再读global并写[rows,2048] hidden；融合后只写hidden。T=8192 rows=73,728，逻辑上gate_up写、gate_up读、hidden写合计1,509,949,440 bytes，融合后hidden写为301,989,888 bytes，逻辑减少1,207,959,552 bytes（1.125 GiB）。这不是实测DRAM流量或确认速度；实际写回和cache behavior仍须验证。

本地`third_party/cutlass-4.3.5/include/cutlass/gemm/kernel/default_gemm_grouped.h`与`gemm_grouped.h`确认C004的public ColumnMajor问题经过内部交换，mainloop是token×channel。`arch/mma_sm80.h`确认使用`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`，`epilogue/threadblock/epilogue_direct_store.h`和`gemm/warp/mma_tensor_op_tile_iterator.h`给出相邻N channel在一个lane的FP32 pair中。这个实现技术只使用本地CUTLASS source，没有查询或导入网站其他模型trace/solution。

C008把w1从`[gate(2048),up(2048)]`持久交织为`[gate0,up0,gate1,up1,...]`，再按原方式pack为`[E,K,M]`。第一段GEMM public问题仍是(4096,tokens,K)，TB/warp/instruction/stages和device-only scheduler均保持C004。专用pair-reducing epilogue跳过普通完整4096 channel输出，直接以stride 2048写[rows,2048] hidden；第二个GEMM继续消费C004相同的hidden行式布局。删除gate_up workspace和独立silu_multiply kernel。

为保持C004数值链，accumulator pair先分别BF16 rounding，再转换FP32执行`gate/(1+expf(-gate))*up`，最终再写BF16。并非直接消费unrounded FP32 gate/up。第二GEMM与combine不变。

## 五向与验证计划

- 调度：grouped mainloop和各group的真实token数保持，删除一个SiLU launch；不修改score规则。
- 计算：保持原E/K/topK/K reduction/FP32 tensor-op accumulation及reference语义；无FP8、CUDAGraph重放结果或缩减实际工作。
- 访存：目标是减少1.125 GiB逻辑中间读写，但实际DRAM/sector数据尚未取得；窄BF16写回可能抵消收益。
- 通信：本轮不隐藏route-count D2H和metadata H2D，它们可能继续限制小shape。
- 重叠：无额外stream/CUDA graph；融合不包括第二GEMM或combine。

预建在GPU6物理UUID mask下先验证pack address/value、C004/C008原样对照和nominal。若模板编译错误只记构建失败，不写性能结论。若首次索引错误不推定算法失败，在独立run目录留证与修补。有效构建后按T=1/8192/1000/512，seed2026、双方10 warmup、15 samples×3轮AB/BA及逐样本L2 flush测量；每call前后观察SM/memory/event reasons，仅整轮完全一致的轮给speedup。现有workspace_bytes与pack_weights ABI尽量保持不变，避免改变comparison/audit的调用契约。局部收益不是官方分数，晋级仍必须完整54组合、9/9 audit及未修改官方计时器的六档原始官评。

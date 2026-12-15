# R019 after：真正的C008扩展编译失败，未进入计时

`paired-c004-c008/compare.log`及同名`.launcher.json`记录了真实启动时间2026-12-13T10:33:50Z到10:35:27Z、完整命令和exit 1。候选CUDA扩展在nvcc编译阶段失败，没有生成compare.json；没有C008 nominal correctness、raw timing、paired speedup或官方score。

## 原因与边界

本机CUTLASS 4.3.5的`PredicatedTileIterator`没有公开的`threadblock_offset`、`pointer`、`stride`或`extent`字段。C008原实现读取这些成员，产生7个编译错误；编译器展开明确显示类型为`PredicatedTileIterator<...>`，不是假设 compile 接口可兼容。`EpilogueDirectStore`本地参考实现直接读取这些成员，不能照抄到独立的新epilogue类。

这些是扩展构建错误，不是pair地址不符合、输出错误，也不是融合的性能退化。为了不把后的修复混进原始版本，失败`solution.py`和`moe_fused_silu.cu`保存于本run的`failed-source/`。

## 下一轮修复

R020使用公开的`thread_start_row/column()`、`add_pointer_offset()`和`store()`。为C008定义与64x64 warp的`m16n8k16` accumulator pair对齐的output thread map；64个pair完成64个BF16 hidden输出，iterator仍检查原始完整问题尺寸的row/column范围。主循环、首段public problem `(4096,tokens,K)`、第二段和权重交织策略不变。

候选修复前不会把本run标为构建/计时通过。R017/R018也只是启动错误，与本run编译错误分别留档。

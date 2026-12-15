# R019：C008融合候选——完整输入与参数配对

R017的shell重定向父目录失败、R018的启动器单测错误以及补充启动时漏掉required `--project`都没有进入CUDA扩展编译或真实nominal。原始错误分别留在各run目录，不把任何一次启动/框架错误归类为CU​​DA实现性能。启动器最终三项CPU测试通过，严格合并stdout/stderr顺序过严的测试只改为检查两条内容都保留，仍验证exit-code与原日志防覆盖。

本run使用真实完整输入集合和显式`--project`。C008的reference/check/benchmark/problem/shapes从C004原样复制，不修改官方reference、计时、shape顺序或评分。C008自身只有`solution.py`和`moe_fused_silu.cu`不同于C004，源码hash已经核验与R017/R018记录相同。辅助文件hash单独保存。

协议：物理GPU6 UUID，T=1/8192/1000/512，seed 2026，C004/C008共享GPU reference state_dict，双方10 warmup、15 samples×3 rounds，AB/BA，每样本128MiB L2 flush。每一call前后记录SM/memory/event reasons，全部一致才给speedup。

假设、交织权重公式、pair-reducing epilogue与BF16中间舍入要求见R017/R018 pre-diagnosis。不过仍需实算验证CUTLASS转置visitor、fragment row和分配stride/边界；这些不凭公式宣布通过。局部配对不替代54组合、9项audit和原始六档。首个有效输出之前不存在C008性能分数。

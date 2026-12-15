# R009：C005 128×256×32 tile配对验证（运行前）

## 固定基线与假设

R006官方完整门禁后的C004是当前最佳候选（官方六档几何平均0.0939，未超过0.1440）。R007的真实CUDA时间线显示：T=8192两段GEMM合计约11.971874ms，非GEMM/gap约1.701824ms；T=512/1000主要仍是两段GEMM及大量专家权重访问。不能用R006与R007的跨运行差值当作候选收益。

C005从C004隔离复制，只把threadblock shape从`128×128×32`改为`128×256×32`；warp仍为`64×64×32`、stages仍为4、device-only grouped scheduling不变。source hash记录在`source-sha256.txt`。packed `[E,K,M]`权重及版本化缓存、路由、gather/scatter、SiLU、down GEMM、combine、BF16数据及官方评估脚本均不改。

假设是较大token输出tile可改善长序列的权重复用/调度；反驳条件是C004同频直接配对没有一致收益，或数值不满足官方容差。T=512用于检查小expert/尾部工作退化，避免将长序列外推到其他档。不会因为静态block数或padding公式就宣布性能改善。

## 五向诊断

- **调度**：test单一的threadblock N维变化，不组入已淘汰的C003或其他tile；device-only调度不变。
- **计算**：BF16进权重，FP32 accumulation/activation及BF16输出保持；不做FP8替代，不改official FLOP或reference。
- **访存**：观察是否从T=8192主要GEMM得到一致收益；实际cache sector/DRAM counter未获得，不伪造MBU。
- **通信**：单物理GPU6 UUID mask，无跨卡通信；D2H route counts和H2D grouped metadata保持。
- **重叠/融合**：此轮不新增stream、graph或epilogue fusion，保持差异可归因。

## 协议和晋级条件

实际运行使用双方相同GPU reference state_dict、相同输入，seed2026，T=8192和T=512，各自10 warmup，15 samples×3 rounds，按round+sample奇偶交错AB/BA。每次调用前后读取物理GPU6的SM、memory clock及event reasons；只有整轮全部括号为完全相同的`(SM,memory,event reasons)`才给speedup。监视并非锁频，不修改NVML/ncu权限。

双方先做nominal correctness。通过屏且有至少三轮合格稳定正收益时才考虑完整54组合、独立9/9 audit及原始六档benchmark。局部速度比不是`peak_fraction`，不加入官方轨迹。R008首次shell重定向失败没有执行候选，该运行另存失败证据，R009使用相同source在新build/output目录重跑。

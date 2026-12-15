# GLM-5.3 Fused MoE · Codex + kimi-3.1-pro

KernelBench CUDA · RTX PRO 6000 Blackwell Server Edition · 物理 GPU5 · [任务](task.yaml) · [记录索引](measurement-index.md)

**保留 C61 · 9.04%**。原始 check.py 返回 PASS，benchmark.py 完成六档并报告 RESULT: OK。首个完整计分基线为 C08。C21 实测回退；C43、C44、C46 中沿用的 C40 分数不重复计点。C62 仅有性能分析和原型。 相对 C08 的六档延迟加速比为 9.543634 / 6.444898 = 1.481×。未锁频，目标 >14.40% 尚未达到。

## 优化前的 PyTorch 参考实现

2026-12-15 在 GPU 5 补测原题 [reference.py](../../benchmarks/kernelbench-cuda/problems-rtxpro6000/01_glm52_fused_moe/reference.py)。逐专家掩码筛选、FP32 矩阵乘法与累加，输出 BF16。输入种子 2026，10 次预热、15 次计时，每次清理 L2，取 CUDA Event 中位数。权重直接在 GPU 初始化，初始化不计时。六档按原题 FLOPs 和 500 TFLOP/s 峰值折算为 **1.173%**。该数值用于对照，不计入参赛成绩。

六档延迟几何均值 **49.695088 → 6.444898 ms**，C61 相对原始实现约 **7.711×**。保留版本沿用历史计时，未同场配对复测。[补测脚本](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/measure_reference.py) · [补测日志](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/gpu5.log)

| T | PyTorch (ms) | C61 (ms) | 加速比 |
|---:|---:|---:|---:|
| 4096 | 76.981346 | 11.382208 | 6.763× |
| 4127 | 73.932030 | 11.383712 | 6.495× |
| 1 | 7.938752 | 0.381120 | 20.830× |
| 8192 | 88.715073 | 16.956127 | 5.232× |
| 512 | 60.701344 | 9.060672 | 6.699× |
| 1000 | 61.903423 | 9.445760 | 6.554× |

## Agent 首版与首次计时

**C01** · GPU 排序并按专家打包，逐专家执行矩阵乘法，CUDA 完成激活与 FP32 加权归并。仅有调试和局部筛选记录，初版无六档成绩。C08 改用 CUTLASS Grouped GEMM。

[solution.py](runs/c01/entry/solution.py) · [glm52_fused_moe_solution.cu](runs/c01/entry/glm52_fused_moe_solution.cu)

首个完整六档测点为 C08（6.11%）。按六档延迟几何均值计算，从 C08 到 C61 为 1.481×。

## 结果与来源

| 记录 | 候选 | Roofline | 延迟几何均值 (ms) | 证据 |
|---|---|---:|---:|---|
| C08 | C08 | 6.11% | 9.543634 | [PASS](runs/c08_cutlass_moe/check-frozen-final.log) · [计时](runs/c08_cutlass_moe/run_full_benchmark-direct2.log) |
| C14 | C14 | 6.55% | 8.893068 | [PASS](runs/c14_dual_tiles/output/check.log) · [计时](runs/c14_dual_tiles/output/benchmark.log) |
| C15 | C15 | 6.94% | 8.397950 | [PASS](runs/c15_batched_tiles/output/check.log) · [计时](runs/c15_batched_tiles/output/benchmark.log) |
| C17 | C17 | 7.43% | 7.839664 | [PASS](runs/c17_host_plan/output/check.log) · [计时](runs/c17_host_plan/output/benchmark.log) |
| C18 | C18 | 8.37% | 6.964322 | [PASS](runs/c18_cublas_grouped/output/check.log) · [计时](runs/c18_cublas_grouped/output/benchmark.log) |
| C21 | C21 | 7.41% | 7.860549 | [PASS](runs/c21_wide_warps/output/check.log) · [计时](runs/c21_wide_warps/output/benchmark.log) |
| C40 | C40 | 8.90% | 6.549164 | [PASS](runs/c40_decode_vector/output/check.log) · [计时](runs/c40_decode_vector/output/benchmark.log) |
| C50 | C50 | 8.97% | 6.497720 | [PASS](runs/c50_shared_overlap/official/check.log) · [计时](runs/c50_shared_overlap/official/benchmark.log) |
| C61 | C61 | 9.04% | 6.444898 | [PASS](runs/c61_adaptive_n256/official/check.log) · [计时](runs/c61_adaptive_n256/official/benchmark.log) |

这里按原始脚本打印的 peak_fraction 乘以 100 显示，单位为百分比。时延按每档 solution 的 variant_end 值复算几何均值。加速比仅相对本项目基线。不同 CLI 的初始实现、设备和预算有差异，不能据此判断 CLI 优劣。目标沿用实验当时的任务卡，未核验实时榜单。

## 保留版本

- [benchmarks/problems-rtxpro6000/01_glm52_fused_moe/solution.py](benchmarks/problems-rtxpro6000/01_glm52_fused_moe/solution.py)
- [benchmarks/problems-rtxpro6000/01_glm52_fused_moe/glm52_cublas_grouped.cu](benchmarks/problems-rtxpro6000/01_glm52_fused_moe/glm52_cublas_grouped.cu)
- [runs/c61_adaptive_n256/official/check.log](runs/c61_adaptive_n256/official/check.log)
- [runs/c61_adaptive_n256/official/benchmark.log](runs/c61_adaptive_n256/official/benchmark.log)
- [源码与日志 SHA-256](results.json)

## 归档边界

2026-12-15 从 test 容器的 projects/codex_kimi31pro_GLM-5.3-Fused-MoE/ 整理。C 表示候选编号。归档未找到独立的 C03 记录。保留同编号不同尝试，按目录补录的时间仅表示整理时间。C61 的 evidence 和 official 计时日志相同，只计一次。首页旧结论 C50 已由 C61 取代。

保留历史源码与实验文本，原日志和脚本中的路径指向原环境。复现需 Linux、匹配的 PyTorch/CUDA、SM120 与 CUTLASS 4.3.5。按保留版本文件列表在独立的任务副本中放入 solution.py 和同名 CUDA 文件，核实 include 路径后再执行 check.py 和 benchmark.py。原始源码保持哈希不变。未复制二进制、构建缓存与大型分析跟踪，未在本机重新跑 GPU。历史引用和旧字段仅作溯源，未生效的原始分数与倍率不进入仪表盘。

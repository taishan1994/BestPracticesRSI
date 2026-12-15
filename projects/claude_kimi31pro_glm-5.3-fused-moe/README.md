# GLM-5.3 Fused MoE · Claude + kimi-3.1-pro

KernelBench CUDA · RTX PRO 6000 Blackwell Server Edition · 物理 GPU6 · [任务](task.yaml) · [记录索引](measurement-index.md)

**保留 C010 · 9.67%**。原始 check.py 返回 PASS，benchmark.py 完成六档并报告 RESULT: OK。C001 为 R000 基线。C010 在 R027 取得最高分。R071 的 N64 配对缺少两档足够的同频样本，未替换 C010。 相对 C001 的六档延迟加速比为 6.417105 / 6.025737 = 1.065×。未锁频，目标 >14.40% 尚未达到。

## 优化前的 PyTorch 参考实现

2026-12-15 在 GPU 6 补测原题 [reference.py](../../benchmarks/kernelbench-cuda/problems-rtxpro6000/01_glm52_fused_moe/reference.py)。逐专家掩码筛选、FP32 矩阵乘法与累加，输出 BF16。输入种子 2026，10 次预热、15 次计时，每次清理 L2，取 CUDA Event 中位数。权重直接在 GPU 初始化，初始化不计时。六档按原题 FLOPs 和 500 TFLOP/s 峰值折算为 **1.176%**。该数值用于对照，不计入参赛成绩。

六档延迟几何均值 **49.547004 → 6.025737 ms**，C010 相对原始实现约 **8.223×**。保留版本沿用历史计时，未同场配对复测。[补测脚本](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/measure_reference.py) · [补测日志](../../benchmarks/measurements/glm-5.3-fused-moe/2026-12-15/gpu6.log)

| T | PyTorch (ms) | C010 (ms) | 加速比 |
|---:|---:|---:|---:|
| 4096 | 76.921249 | 10.334880 | 7.443× |
| 4127 | 73.917473 | 10.340640 | 7.148× |
| 1 | 7.773184 | 0.415424 | 18.711× |
| 8192 | 88.635361 | 13.702080 | 6.469× |
| 512 | 60.796799 | 8.807968 | 6.902× |
| 1000 | 62.118977 | 8.934176 | 6.953× |

## Agent 首版与首次计时

**C001** · CUDA 路由与归并，257 组 cuBLAS BF16 Grouped GEMM，复用工作区。首版即通过检查并完成六档计时。

[solution.py](benchmarks/problems-rtxpro6000/01_glm52_fused_moe/solution.py) · [moe_cuda.cu](benchmarks/problems-rtxpro6000/01_glm52_fused_moe/moe_cuda.cu)

首个完整六档测点为 C001（9.08%）。按六档延迟几何均值计算，从 C001 到 C010 为 1.065×。

## 结果与来源

| 记录 | 候选 | Roofline | 延迟几何均值 (ms) | 证据 |
|---|---|---:|---:|---|
| R000 | C001 | 9.08% | 6.417105 | [PASS](runs/r000-cublas-grouped-workspace/official-pipeline/check.log) · [计时](runs/r000-cublas-grouped-workspace/benchmark-resume/benchmark.log) |
| R010 | C004 | 9.39% | 6.206723 | [PASS](runs/r006-c004-official-build-fix/check.log) · [计时](runs/r006-c004-official-build-fix/benchmark.log) |
| R024 | C008 | 9.53% | 6.113460 | [PASS](runs/r024-c008-official/check.log) · [计时](runs/r024-c008-official/benchmark.log) |
| R027 | C010 | 9.67% | 6.025737 | [PASS](runs/r027-c010-device-groups-lda/official/check.log) · [计时](runs/r027-c010-device-groups-lda/official/benchmark.log) |

这里按原始脚本打印的 peak_fraction 乘以 100 显示，单位为百分比。时延按每档 solution 的 variant_end 值复算几何均值。加速比仅相对本项目基线。不同 CLI 的初始实现、设备和预算有差异，不能据此判断 CLI 优劣。目标沿用实验当时的任务卡，未核验实时榜单。

## 保留版本

- [benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/solution.py](benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/solution.py)
- [benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/moe_fused_silu.cu](benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/moe_fused_silu.cu)
- [runs/r027-c010-device-groups-lda/official/check.log](runs/r027-c010-device-groups-lda/official/check.log)
- [runs/r027-c010-device-groups-lda/official/benchmark.log](runs/r027-c010-device-groups-lda/official/benchmark.log)
- [源码与日志 SHA-256](results.json)

## 归档边界

2026-12-15 从 test 容器的 projects/claude_kimi31pro_GLM-5.3-Fused-MoE/ 整理。R 表示登记轮次，C 表示算子版本。原登记缺号 R015–016、R021–023 对应的运行材料已分别并入 R013–014、R018–020，不能按运行目录再记一轮。R000 有启动、恢复、正式计分三个阶段。早期 GPU5 的硬件记录仅供溯源。

保留历史源码与实验文本，原日志和脚本中的路径指向原环境。复现需 Linux、匹配的 PyTorch/CUDA、SM120 与 CUTLASS 4.3.5。按保留版本文件列表在独立的任务副本中放入 solution.py 和同名 CUDA 文件，核实 include 路径后再执行 check.py 和 benchmark.py。原始源码保持哈希不变。未复制二进制、构建缓存与大型分析跟踪，未在本机重新跑 GPU。历史引用和旧字段仅作溯源，未生效的原始分数与倍率不进入仪表盘。

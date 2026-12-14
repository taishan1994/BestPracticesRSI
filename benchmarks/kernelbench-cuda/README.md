# KernelBench CUDA · RTX PRO 6000

三项实验共用 [KernelBench 的冻结版本](https://github.com/Infatoshi/kernelbench.com/tree/abdcfe5932140a10da8cb27795000e34f6734425/benchmarks/cuda)。本目录保留三个题目的检查、评分、参考实现、形状及公共模块，许可证见 [LICENSE](LICENSE)。GLM 的 11 个评分文件已按实验的 [SHA-256 清单](../../projects/dsh_kimi31pro_glm-5.3-fused-moe/bench/grader-manifest.json) 核对。

| 题目与项目 | 保留候选 | 本地成绩 | 取舍 |
| --- | --- | --- | --- |
| [01 · GLM-5.3 Fused MoE](../../projects/dsh_kimi31pro_glm-5.3-fused-moe/README.md) | R23 | 8.53% | R27 全量通过，回落到 8.47% |
| [02 · DeepSeek NSA](../../projects/dsh_kimi31pro_deepseek-nsa/README.md) | R50 | 1.27642 ms | R48 同窗对照退步，保留完整验收的 R50 |
| [03 · MegaQwen Decode](../../projects/dsh_kimi31pro_megaqwen-decode/README.md) | R24 | 1,798.63 tok/s/GPU | R25–R28 四档均值均未超过 R24 |

上述数值对应历史单卡测量。单轮领先不等于稳定收益。三项任务使用不同指标，不能跨行比较分数。主图采用各自原记录的可比轨迹，表中还保留局部筛选、失败、复验与补录。补录记录以归档时间登记，日志原始位置记在各轮 archive/result.json。

## 复现保留候选

在安装了 CUDA 开发工具、PyTorch、PyYAML 和 Ninja 的 Linux GPU 环境，从仓库根目录执行。GLM 代码还依赖 PyTorch 源码树中的 CUTLASS 头文件，路径见对应的 solution.py。每次创建独立评分目录，保持评分源码原样。

```bash
set -eu
workdir=$(mktemp -d)
cp -R benchmarks/kernelbench-cuda "$workdir/cuda"
problems="$workdir/cuda/problems-rtxpro6000"
cp projects/dsh_kimi31pro_glm-5.3-fused-moe/candidates/r23/{solution.py,r23_cutlass_grouped.cu} "$problems/01_glm52_fused_moe/"
cp projects/dsh_kimi31pro_deepseek-nsa/kernels/deepseek_nsa/candidates/r50-common-selected/solution.py "$problems/02_deepseek_nsa/"
cp projects/dsh_kimi31pro_megaqwen-decode/kernels/megaqwen_decode/candidates/r24/{solution.py,naive_kernels.cu} "$problems/03_megaqwen_decode/"
# 这里选择一个题目，在空闲 GPU 上跑完整检查和计时
cd "$problems/03_megaqwen_decode"
python check.py && python benchmark.py
```

每个项目的 results.json 登记保留候选与文件校验值，observability/iterations 保存逐轮记录，runs 保留相应证据。历史记录中的旧主机路径是当时的执行环境，迁移后的数据读取与评分均使用本仓库文件。

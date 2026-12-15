# C001 执行计划

- 身份：`c001-cublas-grouped`，父候选无。
- 源码：`solution.py`、`moe_cuda.cu`；固定 C++ CUDA 与 cuBLAS，不调用被禁止的 MoE/DSL。
- 数据路径：GPU 路由计数 → 256 专家前缀扫描和 shared 追加 → BF16 行装箱 → grouped gate/up GEMM → BF16 SiLU-mul → grouped down GEMM → FP32 九路归并 → BF16 输出。
- 计时链包含一次 counts D2H 同步；没有主机逐 expert Python 循环，也没有计时中的 H2D 路由传输。它仍有 gate/up、hidden、down 暂存，不能宣称为单内核完全融合。
- 工作区随 shape 分配并复用，输入/元数据每次重建；权重、输入地址或数值变化都会沿当前 forward 重新计算。

## 实验命令

原始 official `check.py` 和 `benchmark.py` 工作目录固定为 `benchmarks/problems-rtxpro6000/01_glm52_fused_moe/`，候选源码仅在部署步骤复制到该目录。所有测试环境设置：`CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`、`TORCH_CUDA_ARCH_LIST=12.0`，extension build 目录位于本轮 run 下。

首轮只做 T=1 seed42 nominal 冒烟。随后必须执行官方完整 correctness、六 shape benchmark、lint/language gate 与 route/input audit；profile 不改原版计时代码。

## 淘汰条件

- C++ 编译失败经最小修复仍不支持 SM120 grouped API；
- 任意完整 shape、seed、stress case 数值失败；
- 任何路由丢失、shared 缺失、旧输入/旧计数被新调用消费；
- 性能优于基线但频率或执行路径不一致；
- 无法证明计时包含所有实际计算和输出写回。

失败保留原始日志和父源码，不覆盖既有结果。

# GLM-5.3 Fused MoE 算子任务契约

## 任务与瓶颈

- 项目：`projects/claude_kimi31pro_GLM-5.3-Fused-MoE`；单 layer 完整 MoE，输入提供路由，不负责路由打分。
- 目标：在单个 RTX PRO 6000 上实现真实 CUDA BF16 MoE，全六档官方 roofline 分数严格高于榜首 0.1440。
- 父候选：无。候选 1 使用自实现路由与 CPU 端 grouped-GEMM stream 调用，不是已完成的融合，必须诚实描述。
- 任务架构：256 routed experts 加 1 个 shared，top 8；一般路由约 4.6 KB 权重/token；12.046875 GiB 常驻权重，188 SM。
- 瓶颈路线：小 T 穷举全部专家权重几乎无法达到小 T 高分，重点优化有效专家访问；大 T 需把每专家有效 token 组排为高 tensor-core 利用率的 GEMM。shared 主线和 routed 主线需要分别计时。
- 硬件测量：用户于 2026-12-13 指定 GPU6；三次独立验收的 VRAM copy 为 1461.975–1462.394 GB/s，BF16 GEMM 为 409.015–413.246 TF/s。设备 UUID 为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，验收报告见 `hardware/acceptance/rtx-pro6000-gpu6-20261213/report.md`；不使用存在未知资源占用的其他 GPU。

## 输入输出和合法语义

- `x`: `[T,4096] contiguous BF16`；`expert_ids`: `[T,8] contiguous int64` 且取值 `[0,256)`；`expert_weights`: `[T,8] contiguous BF16`。
- 输出 `[T,4096] BF16`，每个有效 token 都加入 shared，并逐个加入由 weight 加权的 top-8 routed 输出。不可省略专家、做结构稀疏化或基于输入内容缓存答案。
- 每专家内部 gate/up 分别为 `[rows,2048]`，h=`silu(gate)*up`，down 为 `[rows,4096]`。输入/权重是 BF16，累加为 FP32；输出差异允许与其他合理的 FP32 accumulated order 不同，但需 official checker 通过。
- 尾块 use load masks；T 可变化，每专家 row count 由实际输入生成。
- 状态：通知名必须与 `reference.Model.state_dict()` 相同，参数名、shape、dtype 均相同；不得存下路由或从特定 seed 推导输出。
- Reference/timing: 项目 `benchmarks/problems-rtxpro6000/01_glm52_fused_moe/`，源版本保持原样。不改变评分程序、明确固定题目之外的时间或工作量。
- 允许原生 CUDA、C++ extension、CUB、CUTLASS C++、cuBLAS/CUDA；禁止 Triton、CuTe Python DSL、预构建 MoE、vLLM、flashinfer、megablocks、scattermoe 与问题列出的其它捷径。

## workload 矩阵

| 场景 | 输入 | shape | 验证命令 | 证据 |
| --- | --- | --- | --- | --- |
| 官方小规模反馈 | seed 42、123、456 包含官方压力 case | T=1、512、1000 筛选；所有正式 gate 仍全量 | 官方 `check.py`；`smoke.py` 只使用原生 reference 计算，只在真正带专用契约的缩小测试中缩小权重 | `runs/<id>/` |
| 官方完整验收 | 同上并改变权重 scale | T=4096、4127、1、8192、512、1000 | 原始 `check.py` 必须 PASS | `runs/<id>/check.log` |
| 正式性能 | seed 2026 | 六个 T 原文顺序 | 原始 `benchmark.py`，按配对与频率协议重复 | `runs/<id>/benchmark*.log`、`environment.json` |
| 数值及路由审计 | 连续同址换值、新址同值、权重改值、t=1,512,1000,4096,4127,8192 | 全部输入路径，重复请求，空专家/单专家及重度倾斜覆盖 | 项目 `audit.py` | `runs/<id>/audit.json` |

## 门禁

1. 有效性：全路由全集，无空指针和计数滞后；以安全指针保障空专家但空专家不计为已实际工作。末行尾块均通过 mask。
2. 正确性：未经改动的 official check PASS；缩 shape / 只测 nominal 不能替代。
3. 分数：原始六档官方 benchmark 全量有效，公开榜首大于阈值；缺 shape 或计时入口不同时不报分数。
4. 配对：相同固件、GPU、温度/功耗、实际 SM/memory 档、工具链、输入、权重复制是前提。正式尽量锁定 2415/12481，但 NVML 拒绝权限则依观测有效档逐轮记录。原始官方成绩另保存。
5. 真伪：独立审读源码、Profile kernel 发射、观察不同 pointers 更新、权重各异、相同地址不同值；正确性与计时必须同源。

## 实现计划

初版本地 heap 析构路由排序，按专家记录 row offset、token、lane、weight，persistent host workspace 不在计时中 memcpy H2D。每个专家通过 cuBLAS grouped BF16 GEMM 完成 gate/up 和 down，而中间 activation 与 reduction 使用自有 CUDA kernel。小 T 保持正确性优先。后续看清 profile，选取减少 GEMM 中间流量、预取权重、合并 epilogue 或统一分组 GEMM 调度的具体改动。

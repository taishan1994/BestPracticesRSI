# GLM-5.3 Fused MoE 优化计划

## 目标与固定条件

- 项目：`projects/claude_kimi31pro_GLM-5.3-Fused-MoE`；目标为原始官方六 shape 几何平均 `peak_fraction > 0.1440`，强余量目标 0.1500。
- 设备仅限物理 GPU6（UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`），验收报告：`hardware/acceptance/rtx-pro6000-gpu6-20261213/report.md`。
- 冻结 correctness/reference 和 benchmark/timing；不使用榜单其他模型的源码、trace 或解题记录。BF16 权重，FP32 累加，所有 token–expert 对及 shared expert 均执行。
- 不设 GPU 小时、墙钟小时或候选数量预算，也不以预算用尽作为停止条件（按用户指令删除预算）。晋级门禁不变：候选必须通过原始全量 correctness、独立构建、至少三轮同实际频率 A/B 与完整官方六档。

## 成本账（规划估算，不是实测成绩）

每个专家执行 gate、up、down 三个 GEMM，共 `6*H*I = 50,331,648 FLOP`；每个专家 BF16 权重为 50,331,648 字节，全体 routed+shared 权重为 12.046875 GiB。每 token 九份专家工作量，总计 452,984,832 FLOP。GPU6 的 8192³ 验收值为 BF16 409.015–413.246 TFLOP/s、显存复制（读+写）1461.975–1462.394 GB/s。复制带宽不能直接当成纯权重读取上限，这里只用于量级核对。

| T | 总 FLOP | 路由权重复用前提 | 待实测的关键限制 |
| ---: | ---: | --- | --- |
| 1 | 0.453 GFLOP | 只访问 8 routed+1 shared 的约 453 MB 权重 | 小 M GEMM、路由元数据同步、权重读取 |
| 512 | 231.928 GFLOP | 通常几乎全部 routed 专家非空 | 权重流和小 M tile 利用 |
| 1000 | 452.985 GFLOP | 同上 | 小/中 M GEMM 与权重流 |
| 4096/4127 | 1855.426/1869.468 GFLOP | 每专家约 128 个 routed 行 | grouped GEMM 效率、路由不均和中间访存 |
| 8192 | 3710.852 GFLOP | 每专家约 256 个 routed 行 | BF16 tensor-core 利用与权重/激活流量 |

不将这些简化估算当成任务可达上界：真实候选包含路由装箱、gate/up 暂存、SiLU-mul、down 暂存和归并流量，且每个专家的 M 不同。

## C001：真实完整实现

父候选为空。输入的 routed pair 在 GPU 上按专家计数、前缀扫描并装箱，shared 行紧随 routed 行。`cublasGemmGroupedBatchedEx` 以每专家实际 M 调用两组 grouped BF16 GEMM；中间 gate/up 与 hidden 为 BF16、GEMM 为 FP32 compute。自写 CUDA kernel 完成 gather/scatter、SiLU-mul 以及 routed 加权加 shared 的九路 FP32 归并，最终只转一次 BF16。临时空间在 forward 之间复用，但 counts、inverse、metadata 和所消费工作区均按当前输入重建，不缓存答案。

首个可反驳假设：按实际专家 M 组织 grouped GEMM 和固定九路归并能形成全六 shape 可运行实现，并避免每个 expert 单独进行三次库调用。由于没有已实现的父候选，本轮只建立绝对基线，不宣称相对加速。

## 验证与后续分支

1. 在 GPU6 编译并执行 T=1 nominal 冒烟；若库布局、stride 或路由元数据错误，先做最小差分修复。
2. 执行原始 `check.py` 全六 shape × 三 seed × nominal/small/large hidden；任一项失败即拒绝候选。
3. 执行原始 `benchmark.py`，保留六个绝对延迟和 score，不以缺 shape 或自写计时替代。
4. 对实际发射做 profile，分别归因计数/D2H 同步、gather、两组 GEMM、activation 和 combine。若 grouped API 在小 M 效率差，优先比较 SM120 CUTLASS grouped GEMM 或专用小 M 路径；若中间流量显著，再评估 epilogue/mainloop 融合。
5. 只有全量正确性与性能都可复现时晋级；后续新候选继承明确源码哈希，失败回退到 C001。

## 停止条件

达到强目标并完成独立确认；或发现任务固定条件下的成本证据与目标矛盾时，保存实测并报告缺口。不能改变评分或省略真实工作来补齐分数。

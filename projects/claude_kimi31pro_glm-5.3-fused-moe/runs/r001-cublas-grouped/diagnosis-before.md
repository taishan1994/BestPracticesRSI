# R1 瓶颈诊断 before：C001 grouped BF16 MoE

## 运行与协议

- 运行：`r001-cublas-grouped`；候选 `c001-cublas-grouped`；父候选无。冻结评分见 `benchmarks/experiment-protocol.md`。
- 设备：仅物理 GPU6，UUID mask 后在进程内为 CUDA ordinal 0；验收引用 `hardware/acceptance/rtx-pro6000-gpu6-20261213/report.md`。
- 输入：官方六档 T=4096/4127/1/8192/512/1000；正确性 seed 42/123/456 与 numeric stress，性能 seed 2026；官方 10 warmup、15 samples、128 MiB L2 flush 和 CUDA event median。
- 本轮先做 T=1 冒烟，尚未运行官方完整检查或计时。正式门禁不允许用冒烟替代。

## 瓶颈证据与五向分析

当前只有任务工作量、硬件验收及代码路径证据，没有 C001 的 profile。主要关键路径是由两个 grouped GEMM 连接的完整 MoE；以下均为待测假设。

| 方向 | 当前观测与证据 | 原因假设及竞争解释 | 关键路径 | 下一项区分实验 |
| --- | --- | --- | --- | --- |
| 调度 | 计划只有 GPU 计数、一次小 D2H counts 同步、两组 grouped GEMM 及若干小 kernel | 256 专家元数据与同步可能影响小 T；实际 grouped API 的调度策略未知 | 待 profile | 比较各 kernel/空隙与 D2H 时间，核对真实 launches |
| 计算 | 总有效工作量是 `T*9*6*H*I`；每专家 M 由输入决定 | 小 M tensor-core tile 利用不足；大 T 可能接近 GEMM 验收效率 | 是 | 逐 shape 绝对 TFLOP/s、GEMM shape/发射 profile |
| 访存 | 全 routed+shared 权重 12.046875 GiB；T1 只应访问九专家；另有 gate/up、hidden、down 暂存 | 小中 T 受权重流限制；中间 BF16 读写可能占额外流量 | 是 | 分阶段计时与实际字节量，不将复制带宽当纯读带宽 |
| 通信 | 单 GPU，无 collective、NVLink 或网络通信 | 不适用 | 不适用 | 无需 NCCL/RDMA |
| 重叠 | C001 先串行实现，不宣称计算/通信重叠 | gather 与 metadata 可能有独立部分，但首版未调度重叠 | 待 profile | 先看串行基线，后续只有时间线支持才评估重叠 |

MFU/MBU：候选尚未测量，不填百分比。计划用官方有效 FLOP 口径除以官方 median 延迟报告 TFLOP/s 和 `peak_fraction`；硬件参考同时列出官方 500 TFLOP/s 评分分母与本机三轮 8192³ 409.015–413.246 TFLOP/s，二者不混用。权重字节按实际非空专家核算，暂存字节另列，暂不按总 DRAM 计数宣称 MBU。

## 优化假设与局部验证

- 假设：以实际 M 的 grouped GEMM 加自写 routing/activation/combine，可在不省略任何专家的情况下建立完整 BF16 MoE 基线。
- 预期信号：T=1 输出形状正确且 official correctness 的误差在容差内；profile 中两组 GEMM 覆盖所有输入 pairs，shared 所有 token 均执行。
- 反驳条件：非有限/输出偏差超容差、缺少路由、非法指针或 grouped API 不支持目标 SM120；任一发生即修复或淘汰，不做性能晋级。
- 最小验证命令与原始输出保存在本运行目录 `commands-and-preflight.log`、`smoke-t1.log`。

## 端到端确认

尚未测量。首个绝对结果不是相对收益，也不会自动成为确认最优；之后与父候选做同协议对照。

## 重新定位与下一步

待 `diagnosis-after.md` 根据 correctness、原始 benchmark 和 profile 补充。当前预算使用主要为 GPU6 三轮硬件验收；本轮实现、编译和测试均计入候选预算。

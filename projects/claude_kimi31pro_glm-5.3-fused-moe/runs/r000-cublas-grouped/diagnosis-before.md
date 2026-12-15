# 第 0 轮瓶颈诊断：before

## 运行与协议

- 项目/运行：`projects/claude_kimi31pro_GLM-5.3-Fused-MoE`，`r000-cublas-grouped`，2026-12-13 UTC。
- 代码：首个研究检查点；正确性 oracle 与计时代码为项目内冻结的官方 `reference.py`、`check.py`、`benchmark.py`，没有模型 checkpoint。
- 基线/父候选：无，首次建立本地 grouped-cuBLAS 对照；不是网站参赛方案复现。
- 硬件：物理 GPU6 / UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单卡，GPU6 三轮验收通过后执行；不使用时钟锁定。
- 工作负载：BF16，E256、top8、1 shared、H4096、I2048，T=1/512 冒烟后按冻结顺序跑全六档；正确性 seeds 42/123/456，性能 seed 2026。
- 门禁：原始 `check.py` 全 stress、全 shape；原始 `benchmark.py` 10 预热、15 有效试次、L2 flush、CUDA-event median；目标 geomean peak_fraction >0.1440。
- 观测：先 CUDA language gate 和局部数值差分，后用项目支持的工具采集 kernel/间隙。启动编译与 workspace 准备不混入 official steady-state 计时。

## 瓶颈证据与五向分析

主要请求关键路径及主要损失：尚无候选 profile。立项依据是任务本身的九专家计算、实际专家权重流和 top8 路由装箱；以下均为本轮要检验的规划判断，不是已测归因。

| 方向 | 当前观测与证据路径 | 原因假设及竞争解释 | 是否位于关键路径 | 下一项区分实验 / 不适用原因 |
| --- | --- | --- | --- | --- |
| 调度 | 当前没有可执行候选；计划 257 个 group、两次 grouped GEMM，host shape 数组需要 D2H 计数同步 | host 同步、小 group 调度、CPU 提交和多 kernel 间隙可能主导；竞争解释是 GPU GEMM 本身已占满 | 待测 | profiler 关联 forward、DtoH 与实际 GPU 发射；比较局部阶段 |
| 计算 | GPU6 8192³ BF16 GEMM 409.015–413.246 TF/s；每专家实际 M 随路由变化 | 小 M 可能不能复用大方阵效率；gate/up 的 N=4096 和 down 的 K=2048 也可能选择不同低效率内核 | 待测 | 按 shape 统计每专家 M，记录实际 grouped GEMM 时间与六档绝对延迟 |
| 访存 | 全权重 12.046875 GiB；@1462 GB/s 纯读流规划下界 8.848 ms；pack、activation、down、combine 另有流量 | 冷 L2 权重与中间张量往返可能主导；竞争解释是 group tile 尾块/算术效率 | 待测 | 扫描六档并核对有效专家，profile 可采时保留 DRAM 计数与 flush 口径 |
| 通信 | 单卡，无 inter-GPU 工作；计数 D2H 明确用于 host shape | D2H 是同步/搬运问题而非互联通信；其余无集合通信 | 仅 D2H 待测，其余不适用 | 统计拷贝大小和同步时长，不把其归因为网络 |
| 重叠 | 计划单 stream、完整数据依赖 | shared 主线理论上可与 routed 部分并行，但会争用权重带宽与 tensor cores | 本轮不启用 | 后续先取得无重叠基线；按时间线判断多流是否真的有净收益 |

MFU/MBU与算子效率的测量约定：官方 `peak_fraction` 为 `T*9*6*H*I/(官方实测 ms*1e-3)/1e12/500`，单卡、BF16、稠密等效 FLOP；不算实际稀疏执行比例。硬件参考另有官方 500 TF/s 与本机实测 BF16 409–413 TF/s，两个分母不混用。MBU 未测，12.046875 GiB/1462 GB/s 只作规划读流下界。实际 DRAM 流量、每专家计算效率和 MFU 在获得对应 profile 前不填。

## 优化假设与局部验证

- 最高优先级：先建立完整真实计算闭环，以确认调度、计算和访存中的实际首要损失；不假定已有热点。
- 干预：CUDA 路由装箱 + shared/routed 共 257 groups + 两次 BF16 grouped-cuBLAS GEMM + CUDA SiLU-mul + FP32 合并；含真实 D2H 计数同步。
- 预期信号：原始小规模差分通过、全部真实 pair 被消费、能看到对应 GEMM kernel；若 group_size=1 不能有效运行或误消耗空 group，立即检查并记录失败。
- 反驳条件：language gate 或数值 gate 不通过；输出不随权重/输入改变；空专家和尾块错误；任何计时绕过真实路由、权重或必要写回。
- 局部命令：在冻结 problem 目录放入该轮 `solution.py` 与 CUDA 源，先 `python check.py` 的小范围独立 smoke/audit（不修改原始 checker），然后原始 `python check.py`；性能使用原始 `python benchmark.py`。
- 局部结果：尚未运行。只有 local gate 成功才进入官方全量；官方全量未完成前不更新已确认最优。

## 端到端确认

尚无测量；本轮只是初始基线，不计算相对父候选收益。若成绩超过公开汇总目标，仍需至少三轮同条件确认、完整质量矩阵与源码审计。

## 重新定位与下一步

等待首份实际 profile/六档结果后填写 `diagnosis-after.md`，并决定下一项区分实验；不沿用规划成本模型作为实测瓶颈。

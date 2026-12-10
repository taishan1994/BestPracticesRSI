# 外部 GPU 算子榜单复现

**标签** GPU 算子、KernelBench、配对复测、L2 缓存、GPU 频率

用同一 GPU、主机和已冻结的评分程序重新计时基线与候选。每档保留样本规模、计时统计、绝对延迟和倍率，再依上游定义聚合。若用不同 CPU、GPU SKU 或评测版本，从本地结果中独立标记外部标杆。即使本地倍率达到目标，也保留同榜环境的正式复测门槛。

对一次启动等执行约束，计时之外保存实际 launch 数及对应源码入口。多阶段候选可以用于筛选和瓶颈归因，最终验收时需要核对这些约束以及完整形状矩阵和状态更新。

如果两个候选各自对不同时间窗口的 eager 基线计分，用相同种子创建彼此独立的状态，交错执行候选并保留绝对延迟。Kimi-Linear 的前三层融合单轮倍率上涨，但配对复测确认在 8k 和 16k 分别慢 13.6% 和 10.5%。该证据决定后续研发从较快候选推进。 [配对原始证据](../../projects/pro6000_KLD/runs/r11/prefix-pair.json)

比较保序改写时，缓存按有效历史切片逐元素核对，并比较继续解码后的输出和状态。寄存器用量变化后，另固定共同可用的网格并记录各入口实际准备的线程块数。Kimi-Linear 的路由向量化通过三档、多步状态对照，在固定 376 个线程块后仍慢 12.86%–16.38%。 [逐步和同网格证据](../../projects/pro6000_KLD/runs/r171/paired.json)

若优势随候选准备顺序反转，用相同二进制作 A/A，再为每个种子分别执行 AB、BA。绑定与存储布局相容时，可在顺序执行的诊断里共享同一份权重和暂存。仍保留各库的启动函数、实际网格和每次新建的解码状态，且在共享前后分别做正确性对照。Kimi-Linear 的 16k A/A 差异从 1.785% 降到 0.020%，随后验证直写与块内归一化组合两轮分别快 1.382% 和 1.523%。 [A/A 结果](../../projects/pro6000_KLD/runs/r213/a-a-summary.json) · [优化配对](../../projects/pro6000_KLD/runs/r212/shared-storage-summary.json)

要控制计时试次之间的 GPU L2 缓存残留时，两侧使用隔离进程，在每次计时前对同样大小的独立设备缓冲区做读写并同步，将这段开销排除在计时窗之外。记录设备报告的 L2 容量、扫过的字节数和原版评分文件哈希。保留原本的初始化、热身、形状、解码步数和聚合方法，交替候选的执行顺序，记录每轮实际重测的 baseline、绝对延迟和倍率。试次内正常的状态推进和缓存复用仍包含在测量中。使用独立协议记录结果。 [Kimi-Linear 缓存控制脚本](../../projects/pro6000_KLD/runs/final-validation/prepare_cache_control.py)

怀疑频率造成波动时，可只读采样 SM 时钟，再用同一时钟源的时间戳对齐具体试次，记录采样间隔与窗内样本量。Kimi-Linear 的 8k PyTorch 两次试次耗时 399.88 和 196.18 ms，窗内 SM 频率中位数为 2340 和 2332 MHz。两次频率相近，耗时相差约一倍，需保留各试次原始用时以便继续定位。 [频率与试次证据](../../projects/pro6000_KLD/runs/final-validation/process-clock-summary.json)

来源为 [KernelBench Mega 计时规范](https://github.com/Infatoshi/kernelbench.com/blob/abdcfe5932140a10da8cb27795000e34f6734425/benchmarks/mega/SPEC.md)。本地执行见 [Kimi-Linear R0](../../projects/pro6000_KLD/runs/r0/baseline.json)。

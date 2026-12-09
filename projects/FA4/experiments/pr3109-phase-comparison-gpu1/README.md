# FA4 PR #3109 基线与优化验收

目标为 [FA4 PR #3109](https://github.com/Dao-AILab/flash-attention/pull/3109)，冻结源码为 `064643897f27c3d7b2058743d9e4dbdbf0d66325`。项目历史报告使用过 `PR3901` 名称，对应同一提交。 [项目历史对照](../../archive/2026-11-23/historical/e2e/six-scene-throughput-20261114/pr3901-vs-current-six-scene.md)

## 指标与用例

- Prefill 使用历史 165 个场景，Decode 使用历史 120 个场景。保持各用例的数据类型、形状、布局、掩码及自动 SplitKV。Q、K、V 和页表由用例种子生成，确保两个进程读到同一输入。
- 每场景加速比为原版延迟除以候选延迟。先分别计算 Prefill 和 Decode 的几何平均，对这两个结果再取等权几何平均。总体目标至少为 1.20×。未完成的用例不计作提速，也不以已完成子集代替总体结果。
- 固定物理 GPU 1，在关闭探针时测量 CUDA Graph 重放。筛选、诊断和确认分别保留。每用例检查有限值并抽查独立 FP32 SDPA。必要时对保留同一运算顺序的候选验证完整输出逐位一致。
- 六场景服务吞吐独立记录，避免把单算子加速折算为服务收益。

## 诊断与回归

按 WeaveProfiler 的方法，在独立源码副本上采集 CTA/warp 内阶段，配对异步发起和等待，核对事件及输出，再通过原版与带探针版本检查观测扰动。现有 Prefill 单 QK 累加器只通过 10 个连续 KV D128 形状的小范围验证，进入 165 场景回归后才计算其对整体的影响。Decode 的基线已经使用自动 SplitKV，不能将默认单分片切换到自动分片计算成新增收益。 [现有 Prefill 诊断](../pr3109-weaveprofiler-gpu1/optimization.md)

GPU 1 已复测全部 285 个原版场景，均通过 FP32 抽样校验。Decode 在 24 个形状上筛选了自动、1、2、4、8、16、32 和 64 分片。单请求、分页 KV 4K 形状上，D64 和 D128 的 32 分片分别较原版自动选择快 1.23× 和 1.27×，已将这两组条件写入独立 planner 补丁并安排全量回归。D256 的 128 请求、单长请求形状从 548.74 降到 67.36 µs，等待其他长度分布对照和流水线画像再确定自动切换策略。均为筛选结果。 [Prefill 原版](prefill-baseline.json) [Decode 原版](decode-baseline.json) [Decode 筛选](decode-split-screen.json) [分页 Decode 候选](patch-paged-decode-grain.py)

首轮全量顺序对照得到 Prefill 0.9863×、Decode 0.9731×、总体 0.9797×。Prefill 165 个输出逐位一致，Decode 119 个逐位一致。D64 单请求分页场景改变分片后的输出通过 FP32 抽样容差。未改动路径也出现同向时差，后续用同进程交替回放且独立保留两套编译缓存，复核差异。 [首轮 285 场景对照](phase-pair-r1.json) [交替回放工具](paired-archive.py)

D256 采用设备端基于实际请求长度的有界动态分片预算。第一版的 6 个对照场景均验证了全批请求输出。B128 单长请求案例的原版两侧平均为 556.54 µs，候选为 56.93 µs。B128 均匀 32K 与混合长度两组基本持平。B32 原计划在第一版的启用范围之外，第二版扩展了该范围并复测。首次 Decode IKET 走到了基础类的计算路径，只得到搬运发起标记。已补上该路径的 wait 与 MMA 探针，等待以修正的时间线核对发起与完成配对。 [D256 第一版实测](decode-d256-budget-v1.json)

第二版对 D256 单长请求的提速在 B32 为 **268.68 → 48.72 µs（5.51×）**，B128 为 **555.43 → 57.24 µs（9.70×）**。两档均匀 32K 和混合长度负载的四点速度变化均小于 0.2%。六个场景的所有请求均通过独立 FP32 验证。重分片的两个场景输出舍入有变化，另外四个场景逐位一致。修正后的原版 IKET 在目标 CTA 内配对了 K 和 V 各 256 次等待，K/V 等待中位数均为 0.032 µs，选中 CTA 的 warp 寿命约 611 µs。结果支持检查长请求的串行尾部，带探针的持续时间只用于诊断。 [D256 第二版实测](decode-d256-budget-v2.json) [动态分片补丁](patch-d256-ragged-budget.py)

同进程交替回放测试在第 9 个 Prefill 场景遇到 CUDA 非法访存，未计入正式结果。改用隔离进程复测原版控制组，并安排新版 Decode 的 120 场景回归与候选时间线。总体 1.20× 尚未达到。

B128 单长请求场景的候选时间线已复核。同样选中 CTA 0，主核网格由 256 增至 320 CTA。该 CTA 的逐 warp 生存时间由约 611 降至 60 µs，同一稀疏采样规则下 K、V 各自的 issue–wait 配对数从 256 降至 16，QK、PV 阶段中位数分别保持 0.288 和 0.256 µs。K 等待中位数反而从 0.032 增至 0.224 µs。这个对照支持提速来自拆短单 CTA 的串行 KV 循环，阶段记录没有显示单次搬运变快。 [动态分片时间线摘要](d256-trace-pair.json)

包含分页小头维和 D256 动态分片的候选已完成 Decode 的 120 个场景。以候选前后两次原版中位延迟的平均作为对照，几何平均为 **1.0392×**。117 个输出逐位一致，3 个重分片场景通过数值容差。 [Decode 完整 A/B/A 对照](decode-phase-v2.json)

Prefill 重复原版完成后，165 个场景的 A/B/A 几何平均为 **0.9832×**，候选与原版输出逐位一致。结合 Decode v2 的 **1.0392×**，两阶段等权总体为 **1.0108×**，尚未达到 1.20×。D128 单 QK 累加器在局部测试的收益未推广到全量口径。 [285 场景完整 A/B/A 对照](phase-pair-r2.json)

在 24 个 Prefill 原案例中，Q fragment 驻留寄存器的几何平均加速比为 D64 **1.0027×**、D96 **0.7447×**、D128 **0.9947×**。24 个输出逐位一致。D96 GQA、8K 因果场景的 NCU 对照记录每线程寄存器从 244 增至 255，本地内存 load/store sector 由 0/0 增为 202,637,312/153,452,316。已淘汰全 Q fragment 驻留方案。Softmax 显式 FP32 成对 FMA 的 24 个输出也逐位一致，D64、D96、D128 分别为 0.9966×、0.9981×、0.9992×，未观察到收益。后续筛选覆盖 D64、D96、D192、D256 的 GQA/MQA、2K/8K 和 global/causal/local，给 tile 改动留出独立验证集。 [Q 寄存器筛选](prefill-resident-screen.json) [NCU 本地访存](prefill-resident-ncu.json) [成对 FMA 筛选](prefill-packed-screen.json)

远端实验目录为 `/home/gob001915/agent-evals/fa4-pr3109/pr3901-goal-gpu1-wm7Txn`。目录名保留了启动时的任务标识，实验实际使用 PR #3109 的固定提交。

## 后续实验

Prefill 除跨维度分块筛选外，已安排使用相同输入对照自动 GQA packing 与显式不打包，覆盖 BF16 的 GQA/MQA、512/2K/8K 和三种掩码。选中策略后仍按 165 场景回归。实验 runner 为 [bench-archive.py](bench-archive.py)。

分块筛选完成了 D64、D96、D192、D256 各 12 个场景。D64、D96、D192 的逐场景最优组合几何平均为 1.0007×、1.0009×、1.0032×。D256 的 64×32 tile 在 1024 滑窗的四个 GQA/MQA 场景中提升 5.74%–10.37%，四点均通过抽样 FP32 检查，输出与原 tile 存在舍入差异。已实现只在相同滑窗、头维和设备条件下启用的候选，也安排了 4K、6K 的留出形状及 MHA 对照。筛选收益暂未计入总体。 [完整分块筛选](prefill-tile-screen.json) [D256 滑窗补丁](patch-d256-local-prefill-tile.py)

Decode 以已确认的动态分片 v2 为对照，新增了按查询与 head 分派的 Triton 合并核，适用于 SM120 packed 单 token、小输出网格与不超过 32 个分片。支持设备端 split 数并沿用单分片输出已完成时的跳过语义。固定 split 和动态 split 两种 SM120 配置均离线编译通过，GPU A/B/A 筛选覆盖 24 个场景并对每个请求做独立 FP32 检查。 [合并核](sm120-decode-combine.py) [接口补丁](patch-decode-combine.py)

GQA packing 的 90 个方案对照已完成。显式关闭 packing 后，D64、D96、D128、D192、D256 分别为 **0.9639×、0.8564×、1.0008×、0.9594×、0.9912×**，没有一个点超过 3% 的局部收益，保留原策略。已排入另一个 Prefill 内核实验，使用 warp 投票，在整 warp 的在线 softmax 行缩放系数均为 1 时跳过输出累加器乘法，覆盖 30 个形状。 [packing 筛选数据](prefill-pack-screen.json) [rescale 实验补丁](patch-prefill-unit-rescale.py)

Decode 合并核完成 24 个 A/B/A 场景对照，均通过逐请求独立 FP32 输出和 LSE 验证。相对动态分片 v2，24 点几何平均 **1.0293×**。单请求 4K 连续和分页 KV 的 D64/D128 提速 **20.5%–23.6%**，32K 分页 D128 最慢点下降 **7.3%**。候选已限定到实测的单请求 BF16、4K、D64/D128 GQA 和连续或 256 token 分页 KV，并安排 120 场景 A/B/A 和独立主核、合并核的硬件计数器对照。 [Decode 筛选数据](decode-row-combine-screen.json) [限定启用条件的接口补丁](patch-decode-combine.py)

D256 滑窗 Prefill 的 4K/6K 四个 GQA/MQA 留出场景全部通过 FP32 抽样检查，几何平均 **1.0511×**，两侧原版中位时间差均低于 0.5%。8K 原版两侧漂移约 6%–7%，该长度的筛选收益不稳定。已使用冻结原版加单独的 tile 补丁安排 165 场景复测，排除早期单 QK 累加器补丁的影响。 [Prefill 留出测试与对照](prefill-local-confirm.json)

在线 softmax 的 warp 投票提前退出完成了 30 个场景，输出全部逐位一致，几何平均 **0.9800×**，已淘汰。另安排固定 tile 和编译配置、只翻转原版 LPT／自然 CTA 启动顺序预测的筛选，覆盖 30 个 causal／local 场景，以区分调度顺序对尾部和 KV 局部性的影响。 [rescale 实测](prefill-unit-rescale-screen.json) [调度顺序筛选补丁](patch-prefill-scheduler-screen.py)

限定条件的 Decode 合并核通过了相对 v2 的 120 场景 A/B/A。四个目标点为 **1.177×–1.238×**，阶段几何平均 **1.0046×**，118 个场景与 v2 逐位一致，另外两个场景通过 FP32 抽样检查，且此前已通过对应的逐请求输出和 LSE 检查。此处参考版本是 v2；相对冻结 PR #3109 的数值需要直接复测。 [120 场景增量实测](decode-row-short-full.json)

D128 单请求、分页 4K 的 NCU 归因显示，主核保持 128 CTA，采样耗时 **11.104 → 11.200 µs**。合并核从 2 CTA 扩至 16 CTA，采样耗时 **8.576 → 4.320 µs**。计时来自独立插桩调用。联合候选已排入冻结原版 A/B/A，合入 D256 滑窗 tile、Decode 动态分片与短段合并，移除早期 D128 单 QK 累加器。 [Decode NCU 阶段数据](decode-row-combine-ncu.json)

仅启用 D256 滑窗 tile 的冻结原版完成了 165 场景 A/B/A。四个实际启用场景稳定提速 **5.4%–6.1%**，几何平均 **1.0562×**，四个场景都通过 FP32 抽样，原版 A1/A2 差异小于 0.6%。165 点观测值 **1.0077×**，其中 161 个未改动路径整体波动 **1.0066×**。按未改动场景均为 1.0× 估计，已定位增益对全阶段的贡献约为 **0.13%**。 [Prefill 全量对照](prefill-window-full.json)

另有两个独立 Prefill 候选在固定 CTA 配方下测试搬运与计算重叠。第一项将 D64/D96 的 64×64 配置从单 TMA 缓冲改为双缓冲，计划用同一 CTA 的 K/V 发起和等待、tile/slot 配对验证实际在途深度。第二项将 QK 共享内存到寄存器的预取提前一步，检查依赖隐藏与寄存器占用的取舍。两项均待 GPU 验证。 [TMA 双缓冲补丁](patch-prefill-tma-depth.py) [TMA 探针](patch-prefill-tma-probes.py) [QK 预取补丁](patch-prefill-qk-prefetch.py)

反转既有 LPT／自然 CTA 启动顺序的 30 场景 A/B/A 已完成。仅改变 CTA 顺序，30 个输出均逐位一致，几何平均 **0.9160×**，最慢的 D96 GQA 2K 因果场景为 **0.7906×**。已淘汰全局反转方案，保留原有顺序预测。 [CTA 调度实测](prefill-scheduler-alt.json)

Decode 新增 D256 分页 KV 子页 TMA 试验。沿用同一参数、MMA 和分片计划，在 256 token 物理页中直接 TMA 搬运 64 token tile，子页和物理页编号分别进入 TMA 坐标。该分支只用于固定的 SM120 D256 GQA 单查询、稠密页内布局。GPU 运行已排队，先做数值冒烟验证，再做 20 个分页场景与两个连续 KV 对照。 [子页 TMA 补丁](patch-d256-subpage-tma.py)

另一个独立 Decode 搬运候选保留 cp.async。对 256 token 页内的 64 token tile，由 DMA warp 的一个 lane 获取物理页号并广播，K/V 复用该页号，各 lane 按自己的行坐标直接取地址。CPU 逐 lane 复核了 512 个原版地址映射，均一致。这个候选覆盖 D64/D128/D256，已排入逐请求输出与 LSE 冒烟测试及 26 场景 A/B/A。CUDA 编译运行和性能仍待实测。 [DMA 页号广播补丁](patch-aligned-page-gather.py)

流水线验证器已用实际 IKET 原始记录核对 D256 长尾 Decode。按 CTA、KV tile、缓冲槽和消费者 warp 匹配后，原版 K、V 各 64 个采样 tile 和各 256 次消费者等待完整配对，v2 各 4 个 tile 和各 16 次等待完整配对。两个版本的采样在途深度都为 1。K 从发起到首个消费者等待返回的中位时间由 544 ns 变为 1104 ns，V 由 672 ns 变为 1104 ns。这个时段包含消费者尚未观察到就绪的时间，用于验证分片缩短了串行工作，不能充当搬运完成时间。Prefill TMA 双缓冲复用同一验证器，要求两种深度均捕获同样的 16 个 tile，且插桩前后输出哈希一致。 [原始 trace 复核](d256-ragged-iket-validation.json) [验证器](summarize-iket-pipeline.py)

D256 Decode 增加转置 MMA 对照。只在子页 TMA 数值筛选通过后执行，在同一子页搬运路径上比较已有的 M64N8 转置 QK/PV 布局，避免将数据布局收益与搬运收益混在一起。CPU 调度选择测试 10/10 通过，GPU 验证仍待完成。 [转置布局补丁](patch-d256-subpage-transpose.py)

D96 Prefill 增加非对称流水线候选。64×64 tile 用两个 K 缓冲和一个 V 缓冲，按消费序号计算 V 单槽相位。相对 K/V 都双缓冲，每 CTA 少占一个 V tile，即 12 KiB。已排入 12 场景 A/B/A，验证能否提前发起 K 搬运并避免额外 V 缓冲占用。 [仅 K 双缓冲补丁](patch-prefill-k-only-pipeline.py)

R3 联合候选已完成 GPU 1 上的 285 场景 A/B/A。Prefill 165 场景 **1.0102×**，Decode 120 场景 **1.0454×**，两阶段等权总体 **1.0276×**，未达到 1.20×。Prefill 四个 D256 滑窗启用点为 **1.0544×–1.0612×**，其余 161 点逐位一致，几何平均 **1.0091×**，这部分波动不能归因于滑窗补丁。Decode 115 点逐位一致，五个改变舍入的点均通过 FP32 抽样校验。两条 R3 测点已在实时 Dashboard 验证。 [完整 R3 对照](phase-pair-r3.json)

Prefill 的 64×64 K/V 双缓冲 A/B/A 已跑完 24 场景，全部逐位一致，整体 **0.9610×**。D64 为 **0.9912×**，D96 为 **0.9318×**。D96 四个 global 场景为 **0.8354×–0.8496×**，两次原版中位耗时相差小于 0.5%，已排除该双缓冲方案。保留 D96 仅 K 双缓冲实验，以及单槽、双槽和仅 K 双槽的 Nsight Compute 共享内存、寄存器与驻留 CTA 对照，用来验证资源压力是否抵消了搬运预取收益。 [24 场景双缓冲对照](prefill-tma-depth2-screen.json)

低头维 QK 寄存器预取提前一步的 24 场景 A/B/A 已完成，全部逐位一致。全部 **0.9938×**，D64 **0.9910×**，D96 **0.9967×**，没有可复测的正收益，保留原版预取距离。 [QK 预取结果](prefill-qk-prefetch-screen.json)

D64 GQA 8K global 的 IKET 配对实验已核验。原版与双缓冲每种 K/V 均完整匹配 16 个采样 tile、4 个消费者 warp 和 64 次等待，插桩与同版本未插桩输出一致。K/V 的最大采样在途深度都从 1 增至 2，K 与计算的观测交集从 3.776 µs 增至 7.776 µs，V 从 7.616 µs 增至 13.472 µs。不过 K/V 的等待中位数均维持 32 ns，PV 中位数由 320 ns 变为 384 ns，同场景无探针计时没有提速。观测交集只覆盖选中 CTA 的采样区间。 [相关原始事件摘要](prefill-tma-depth2-trace-verified.json)

新增 D128 Prefill 的 warp 角色拆分候选。64×64 连续 KV tile 将 QK 与 PV 分配给独立 warp 组，并通过共享内存 P 环形缓冲交接。固定 tile 下与原版配对，覆盖 BF16 与 FP16 的 MHA/GQA、2K/8K 和三种掩码，待 GPU 验证。 [D128 warp 角色拆分补丁](patch-d128-warp-specialized-prefill.py)

D96 的仅 K 双缓冲完成了 12 场景 A/B/A，全部逐位一致。整体 **0.9940×**，global **1.0115×**、causal **0.9740×**、local **0.9969×**。保留这一结果用于分析共享内存取舍，当前不作为通用 D96 策略。 [仅 K 双缓冲实测](prefill-k-only-screen.json)

分页 Decode 的子页 TMA 先通过 3 个冒烟用例，完整筛选在 B128 的 512、4K、loguniform 三个场景遇到 RecursionError。复现栈显示错误发生在 CuTeDSL 生成 MLIR 时的 _kernel_main 动态分支展开，尚未进入 GPU 内核。独立的页号广播同样通过 3 个冒烟用例，在 B128 loguniform 遇到同类错误。两组未完成 A/B/A，结果不进入全量轨迹。保留原始失败，新增隔离诊断检查宿主编译栈深限制，并修正转置筛选的连续 KV 对照 ID，使用已经通过子页 TMA 对照的 B8 4K 场景。

D96 GQA 8K global 的 Nsight Compute 验证了共享内存瓶颈。64×64 原版、K/V 双缓冲、仅 K 双缓冲的每 CTA 共享内存分别为 **38.912、63.488、51.200 kB**，共享内存限制的驻留 CTA 分别为 **2、1、2**。寄存器限制三者均为 2 CTA。K/V 双缓冲的实际活跃 warp 比例从 **20.47%** 减至 **10.41%**，Tensor pipe 活跃比例从 **83.01%** 减至 **66.90%**。仅 K 双缓冲恢复到 **20.43%** 和 **84.48%**。这些是单场景独立 profiler 计数，阶段提速仍采用无探针 A/B/A。 [D96 原版与两种缓冲策略的计数器](prefill-d96-depth-ncu.json)

D128 固定 64×64 tile 的独立 QK/PV warp 对照完成，BF16 和 FP16 共 24 场景全部逐位一致，几何平均 **0.8118×**，已排除该配置。 [D128 分工对照](prefill-d128-split-warp-screen.json)

D256 转置 M64N8 子页 TMA 对照完成，12 场景相对普通子页 TMA **1.0233×**。逐请求输出和 LSE 全部通过 FP32 校验，5 个场景逐位一致。B1 分页 4K 为 **1.0809×**，分页 32K 为 **1.0465×**。该对照的参考版本是子页 TMA，暂无相对冻结原版的全量收益。 [转置布局对照](decode-subpage-transpose-screen.json)

B128 子页 TMA 和页号广播在递归上限为 3000 时仍触发同一错误。调用栈显示 CuTeDSL 对子类展开时反复进入 SM120 的同一个 epilogue。已在两个独立源副本中改用显式基类 epilogue 调用，并安排在默认宿主设置下复测原来的三个失败输入。 [编译修复补丁](patch-paged-explicit-epilogue.py)

新增短 KV 单 CTA GQA Decode 路径，使用同一 kernel 完成 QK、在线 softmax、PV 和 LSE 写回。D64/D128/D256 的连续与分页共六个 SM120 cubin 均离线编译通过，三个 GPU 冒烟用例通过逐请求 FP32 输出与 LSE 校验。24 个归档 512 KV 场景 A/B/A 正在运行。 [短 KV 内核](sm120-decode-short-kv.py)

显式基类 epilogue 修复已在默认递归上限下通过子页 TMA 和页号广播各 3 个原失败的 B128 用例，逐请求输出和 LSE 校验均通过。原先的失败筛选仍保留，避免把修复后的冒烟用例当作完整性能对照。

短 KV 单 CTA Decode 的 24 场景相对 R3 几何平均 **0.7610×**，全部逐请求 FP32 输出和 LSE 校验通过。获益集中在连续 KV、B128 的 D64/D128/D256（**1.267×／1.182×／1.191×**）和 B32 的 D64（**1.104×**）。已将这四组限定到正常接口的默认自动分片、连续 BF16 512 KV、单查询 GQA 条件，并安排同形状变长输入与相邻未启用形状对照。 [短 KV 24 场景筛选](decode-short-kv-screen.json) [正常接口分派](patch-short-kv-dispatch.py)

短 KV 正常接口 A/B/A 已完成。12 个验证点全部通过逐请求 FP32 输出与 LSE。8 个启用点平均 **1.1624×**，其中 4 个变长留出平均 **1.2144×**，四个相邻对照逐位一致，平均 **1.0067×**。B32 D64 的变长点 **0.9959×**，大批次的变长收益为 **1.1936×–1.3618×**。已将此分派固定为 R4 候选，安排与冻结原版的 165 Prefill＋120 Decode A/B/A。两个分页候选的修复版正在独立重跑，暂未合入 R4。 [正常接口与变长对照](decode-short-kv-dispatch-screen.json)

子页 TMA 的显式 epilogue 修复版跑完 22 场景 A/B/A，全部逐请求通过输出与 LSE 校验，且相对 R3 逐位一致。22 点几何平均 **1.0062×**。B1／B8 分页子集为 **1.0176×／1.0165×**，B32 单长请求为 **0.9317×**。因此 R4 保持 R3 的分页搬运，待页号广播的修复版和独立转置对照给出是否值得启用的证据。 [修复后子页 TMA 对照](decode-subpage-tma-fixed-screen.json)

页号广播修复版跑完 26 个 A/B/A 场景，逐请求 FP32 输出与 LSE 均通过，并且全部与 R3 逐位一致。整体 **0.9997×**，D64/D128/D256 分页子集分别为 **1.0011×／1.0029×／0.9999×**，未纳入 R4。 [页号广播修复版对照](decode-aligned-page-fixed-screen.json)

D128 B128 连续 512 KV 的 Nsight Compute 确认正常接口实际启动了 _short_kv。R3 与候选网格均为 512 CTA，寄存器从每线程 **247 → 80**，但共享内存限制仍为每 SM 2 CTA。独立采样的 DRAM 吞吐分别为峰值的 **87.53% → 89.47%**，主核 **100.192 → 97.888 µs**。该轮的带探针时延和吞吐仅用于归因，正式数值沿用热缓存 CUDA Graph A/B/A。 [短 KV 分派 NCU](decode-short-kv-dispatch-ncu.json)

Prefill 新增输出 TMA 回写候选，重用现有输出累加器与共享内存布局。密集非 packing、非 SplitKV 的 SM120 由第一消费者 warp 在本地 barrier 后发起输出 TMA，LSE 写回维持原路径。已排入 MHA 跨 5 个头维、2 档长度和三种掩码的筛选，以及 FP16 和 GQA 对照。Python 语法检查已完成，GPU 编译与输出正确性待实测。 [Prefill 输出回写补丁](patch-prefill-tma-output.py)

Prefill 增加同精度实现余量测量。固定同一 GPU、归档 Q/K/V、global 或 causal 单 mask、相同的 5 调用 CUDA Graph，分别计时冻结 PR #3109 与镜像内 PyTorch 的 cuDNN attention。两侧都返回 LSE，分别对选定 query 的输出和 LSE 做独立 FP32 校验。该实验只用于定位哪些场景存在可验证的提速空间，cuDNN 不进入 PR 候选与 285 项验收。已确认容器内原生算子 schema 与 cuDNN 9.20 可用。覆盖 40 个 D64/D96/D128/D192/D256 MHA/GQA 密集场景。 [余量对照 runner 生成器](make-prefill-cudnn-reference-runner.py)

另一个 Prefill 回写候选复用已有 SplitKV 的按累加器坐标写回逻辑，在 dense、非 SplitKV 且未使用独立 PV warp 的预填充直接写最终 O 和 LSE，省去 O 的共享内存往返及 epilogue barrier。原分片路径仍使用分片维。已安排一组 MHA 和一组 GQA 数值冒烟，并在 32 个 BF16／FP16 的 512 token 密集场景对照。 [累加器直接写回补丁](patch-prefill-direct-output.py)

D64/D96 的 64×64 Prefill tile 新增 QK lookahead 候选。复用原 D128 的两组分数累加器，在前一 KV 块的 softmax/PV 前计算下一块 QK，搬运由首个 warp 发起。保留 D128 默认路径。CPU 分派检查 8/8 通过，覆盖原 D128、两种低维、分页、SplitKV 和其他 tile 的启用边界。后续使用固定 tile 的 24 场景 A/B/A 验证是否改善重叠，以及额外累加器是否抵消收益。 [QK lookahead 补丁](patch-prefill-low-dim-qk-overlap.py)

R4 候选侧完成 165 Prefill 与 120 Decode 的 FP32 抽样校验。相对 R3，165 个 Prefill 与 116 个 Decode 输出逐位一致，改变的 4 个 Decode 输出正好是正常接口中的短 KV 启用场景。该比对确认了本轮改动的覆盖范围，正式阶段提速仍取 R4 的 A/B/A。 [R4 增量输出审计](r4-incremental-output-audit.json)

D128 全局 Prefill 新增两块 KV 共用一次在线 softmax 归一化的候选。复用原本同时存活的两组 QK 结果，共享 row max、合并分母，并在两次 PV 之前只做一次旧 O 缩放。保留单块尾部和原因果／滑窗路径。CPU 数学对照覆盖 45 个长度与遮罩组合，输出与 LSE 均达到 1e-12 容差。GPU 将验证 BF16 和 FP16 的 20 个场景，以及 513 token 的奇数块尾部；P 转回输入精度前的处理顺序已改变，GPU 独立 FP32 校验通过后才采用。 [两块合并归一化补丁](patch-prefill-paired-online-softmax.py)

R4 已完成 285 场景的 GPU 1 A/B/A。Prefill 165 点 **1.0073×**，Decode 120 点 **1.0586×**，两阶段等权 **1.0326×**，尚未达到 1.20×。Prefill 161 点、Decode 111 点与冻结原版逐位一致，其余点通过 FP32 抽样。实时 Dashboard 已核验两条 R4 测点。 [R4 全量实测](phase-pair-r4.json)

输出 TMA 首轮两个 GPU 冒烟用例均在 CuTeDSL 参数校验处停止，未进入 kernel。参数位置原是 tiled copy，启用 TMA 时实际传入 copy atom。修复版在 SM120 使用编译器支持的两类 copy union，并在调用共用 epilogue 时分离输出描述符与可选的普通 copy。保留首轮失败记录，已安排修复版复测。 [输出 TMA 修复](patch-prefill-tma-output.py)

同输入 cuDNN 余量对照已完成。40 个场景都通过独立输出和 LSE 检查，相对冻结 PR #3109 的几何平均为 **0.6254×**；D128 为 **0.9372×**。仅 D128 的两个 2K global 场景达到 **1.0151×／1.0422×**。这一实验确认这些密集场景不存在可直接复用的广泛 cuDNN 性能余量。 [40 场景余量对照](prefill-cudnn-headroom.json)

另实现 SM120 的独立 dense Prefill 候选，QK、在线 softmax、PV 与 LSE 在同一 kernel 完成，将 causal 对角块与无需遮罩的大段 KV 循环分离。D64/D128 的 global／causal 四种配置均通过了 SM120 cubin 离线编译；待 GPU 验证同输入输出与 LSE，并与 16 个归档场景的冻结原版做 A/B/A。 [流式 Prefill 内核](sm120-prefill-dense-stream.py)

累加器直接写回完成 32 个 Prefill 场景，全部逐位一致，几何平均 **0.8597×**。D96 GQA/MQA 512 因果下降最大（**0.6036×／0.6256×**）。已淘汰当前写回实现，另保留独立的全局 store 指令、sector 和资源计数对照，验证省掉共享内存往返是否被非向量化写回抵消。 [直接写回结果](prefill-direct-output-screen.json)

QK 提前计算的固定 64×64 tile 对照完成，24 个场景逐位一致，D96 **1.0882×**，D64 **0.9541×**。D96 MHA 的 2K／8K 滑窗形状与 R4 自动选择的历史时延对照约为 **1.19×／1.15×**，该跨轮次对照只用于选择复测范围。已实现 R4 正常接口候选，D96 的 128×64 tile 分配 256 个线程给两组分数累加，并保留 64×64 的 MHA 1024 滑窗路径。按全部 27 个 BF16 D96 场景复测，D64 不启用改动。 [固定 tile 的 QK 结果](prefill-low-dim-qk-overlap-screen.json) [D96 正常接口补丁](patch-prefill-d96-qk-overlap.py)

双块在线 softmax 首轮由 CLI 在进入 GPU 前终止，原因是验证 runner 沿用了缺少 --tile-only 的旧入口。修复后的验证入口从当前归档 benchmark 派生，保留独立 FP32 输出与 LSE 校验，并已重新排队。

输出 TMA 修复版已完成 32 场景 A/B/A，全部逐位一致，总体 **1.0006×**。各头维几何平均在 **0.9919×–1.0094×**，收益未覆盖整体。D256 MHA 2K global 的单点为 **1.0570×**，尚未用独立计数器确认其启用路径及原因，暂未纳入联合候选。 [输出 TMA 修复版对照](prefill-tma-output-v2-screen.json)

已按固定 285 场景审计逻辑工作量。BF16 密集 512／2K／8K 的因果 Prefill 有效 QK/PV 中位分别为 **227.4／332.0／383.6 TFLOP/s**。这些是有效矩阵运算量除以热缓存算子时间。Decode 的归档 KV_bytes 记录分配容量，39 个场景大于请求有效 KV 字节，单长请求最高 **85.56×**，已在诊断中分别保留两类字节数。以 R4 的 1.0326× 为起点，若两阶段等比例增长，各需再提速 **16.21%**；若仅一阶段增长，需再提速 **35.04%**。GPU 1 短 Prefill 的同头维、同掩码长短对照已排入，以定位高覆盖率方案。 [R4 工作量审计](phase-r4-work-audit.json) [可复算脚本](audit-attention-work.py)

直接回写的 Nsight Compute 对照确认 D96 GQA 512 因果退化来自输出指令和流量增加。全局 store 从 **131,072** 到 **819,200**，写入 sector 从 **1,703,936** 到 **6,422,528**，寄存器和理论驻留 CTA 保持一致。已新增把每对相邻 FP16/BF16 分量合并为 32 位 store 的候选，用实际输出校验和同形状回归判断能否收回代价。 [直接写回计数器](prefill-direct-output-ncu.json) [向量写回补丁](patch-prefill-vec2-output.py)

独立 Triton dense Prefill 的 16 个输出及 LSE 均通过 FP32 校验，整体 **0.7168×**，已淘汰。D128 两块共享在线 softmax 修复版 20 个场景均通过输出与 LSE 校验，513 token 奇数尾部也通过；启用的 18 个全局场景平均 **0.9179×**，已淘汰该实现。 [独立 dense Prefill](prefill-dense-stream-screen.json) [双块 softmax 实测](prefill-paired-softmax-v2-screen.json)

D96 两种 tile 都启用 QK lookahead 的正常接口 A/B/A 已完成 27 场景，全部逐位一致，平均 **0.8903×**，已撤掉通用方案。MHA 1024 滑窗的三个场景仍为 **1.0544×／1.1955×／1.1237×**。新候选仅在实际命中这个 dense MHA 滑窗条件时设 64×64 和 QK lookahead，其他调用保持 R4 分派。已安排 512／2K／8K、相邻对照和独立 4K／6K 留出。 [正常接口筛选](prefill-d96-qk-auto-screen.json) [限滑窗分派补丁](patch-prefill-d96-local-qk.py)

R4 短 Prefill 的 NCU 对照显示，D96 MHA 512／2K 局部窗口均为 160 线程 CTA，寄存器与配置的 64 KiB 共享内存各把驻留限制在每 SM 一个 CTA。独立候选把搬运转给首个消费 warp，将 block 降至 128 线程，并请求更大的共享内存 carveout 和两个驻留 CTA。D128 GQA 因果 512／2K 的 Tensor pipe 活跃度分别为 **61.59%／76.82%**，DRAM 吞吐为 **39.69%／14.64%**。这些是独立 profiler 样本，当前未将任何配置推断计入性能收益。 [短 Prefill 计数器](prefill-short-cohort-ncu.json) [D96 驻留实验补丁](patch-prefill-d96-carveout.py)

复用原版既有的四阶 exp2 模拟实现，每组八个 softmax 分量中选两个走 packed FP32，其余留在 SFU，保持遮罩指数为零。CPU 对系数在 [0,1] 内采样的最大相对误差约 **2.99e-6**，未包含 GPU 取整及近似误差。已安排 24 个 D64/D96/D128 BF16 512／2K 场景独立输出和 LSE 验证。 [SFU／FP32 混合路径补丁](patch-prefill-hybrid-exp2.py)

直接 32 位双分量写回已完成 32 场景 A/B/A，输出全部逐位一致，总体 **0.9994×**。相对标量直接写回，向量写回收回了整体退化；相对冻结原版没有覆盖全组的增益。D192/D256 子集为 **1.0148×／1.0210×**，若干点原版两侧相差约 4%–6%。不把时钟／运行波动和未启用候选路径的收益计入联合版本。 [双分量写回复测](prefill-vec2-output-screen.json)

混合 SFU／packed FP32 exp2 走完 24 个同输入 A/B/A 场景。全部通过独立 FP32 输出与 LSE 检查，舍入与原版不逐位相同。几何平均 **0.9702×**，D64／D96／D128 分别为 **0.9563×／0.9769×／0.9776×**，本实现已淘汰。 [混合 exp2 实测](prefill-hybrid-exp2-screen.json)

D256 转置子页 TMA 新增相对 R4 的正常接口确认。候选只在既有转置条件且单请求、至少 64 个 64-token KV tile 时开启子页 TMA；大批次、短 KV 和普通 gather 均保留 R4 行为。原先的 B128 epilogue 修复仍保留在该副本。对照覆盖 8 个归档用例及长度 8192、12337 的两条留出输入，全部要求独立输出和 LSE 校验。 [转置数据流分派补丁](patch-d256-transpose-dispatch.py)

混合 exp2 完成 24 场景 A/B/A，全部通过独立 FP32 输出和 LSE 校验，几何平均 **0.9702×**，已淘汰。 [混合 exp2 实测](prefill-hybrid-exp2-screen.json)

D96 独立滑窗分派的 8 点复测全部逐位一致。512、2K、8K 的原归档目标点分别 **1.0372×／1.2025×／1.1531×**，6K 留出 **1.1357×**，4K 留出则为 **0.9700×**。R5 分派只启用通过验证的 16 头长度与批次组合，4K 保持 R4 原版分派。R5 联合候选已排入冻结原版的 285 项 GPU 1 复测，Decode 使用 R4 已验证配方，转置试验单独运行。 [D96 滑窗复测](prefill-d96-local-qk-screen.json)

D96 折叠 DMA 并提高共享内存 carveout 的方案完成 27 场景，全部逐位一致，平均 **1.0136×**。global／causal 平均分别 **0.9941×／0.9929×**，local 为 **1.0551×**，其中 MHA 2K／8K 分别为 **1.2430×／1.2402×**。R5 已固定为独立滑窗验证通过的候选。另安排 R4、R5、carveout 三组的计数器对照，核验 512／2K 滑窗中实测驻留和数据路径。 [D96 carveout 对照](prefill-d96-carveout-screen.json)

D256 单请求长分页转置完成 10 场景正常接口复测，逐请求输出和 LSE 均通过；5 个输出逐位变化的启用场景为 **1.0117×**，两个留出点 **1.0114×**，10 场景总体 **1.0037×**。相对 R4 的收益低于早先相对普通子页 TMA 的结果，暂不加入 R5。 [正常接口转置对照](decode-transpose-dispatch-screen.json)

短序列 Prefill 新增密集 32×32 causal／local tile。使用两个消费 warp 并折叠 DMA，减少对角线上 tile 的遮罩空算。用同输入的 R4 自动分派做对照，并检查输出和独立 FP32 LSE。筛选覆盖 D64/D96/D128、512／2K、MHA/GQA/MQA 的 36 个场景。Python 语法检查已通过，GPU 编译、数值和性能待实测。 [小 tile 补丁](patch-prefill-compact-causal-tile.py)

D256 单 token 静态 SplitKV 新增 CUDA 程序化依赖启动试验。主 kernel 发出启动信号，combine 在读取中间数据前等待完整写入，测试能否隐藏两段之间的等待。普通分片和对照使用 R4 的同一套算子。GPU 1 队列先跑 2 个 FP32 输出和 LSE 检查，再跑 14 个 CUDA Graph A/B/A 场景，覆盖连续与分页 KV、短长上下文和动态分片对照。 [实验补丁](patch-decode-programmatic-combine.py)

R5 已完成 285 场景 A/B/A。Prefill 165 点 **0.9815×**，Decode 120 点 **1.0280×**，两阶段等权 **1.0045×**，低于 R4 的 1.0326×，暂保留 R4 为最佳全量候选。三个原归档 D96 MHA 滑窗启用点相对冻结原版为 **1.0311×／1.1642×／1.1868×**，分别对应 512／2K／8K；该子集的收益未转化为阶段收益。R5 的 120 个 Decode 输出相对冻结原版的逐位匹配计数与 R4 相同，Decode 无计划内改动，跨轮计时差异仍待直接对照。R5 的 Prefill 和 Decode 实测点已同步到 PR3109 WeaveProfiler 独立轨迹。 [R5 全量实测](phase-pair-r5.json)

D96 MHA 滑窗完成 512／2K 各三版 Nsight Compute 对照。三版网格均为 4096 CTA、每 CTA 共享内存均为 38.912 kB。R4 每 CTA 160 线程，驻留上限 1 CTA/SM。R5 和折叠 DMA＋共享内存 carveout 版均为 128 线程、2 CTA/SM。在 2K 场景，R4／R5／折叠 DMA＋carveout 的 Tensor pipe 活跃占比依次为 **57.84%／71.07%／75.37%**，profiler 内核时长依次为 **414.88／338.62／324.99 µs**。R5 的短 scoreboard 等待较少，但使用的寄存器为 224 个/线程，折叠 DMA＋carveout 版为 162 个/线程。已排入独立试验，分别切换 DMA 折叠、共享内存 carveout 和编译器寄存器分配目标，以 A/B/A 时延和实际驻留计数验证。 [硬件计数](prefill-d96-local-variants-ncu.json) [拆分变量补丁](patch-prefill-d96-occupancy-ablation.py)

32×32 紧凑 Prefill 分块完成 36 场景 A/B/A，每组均通过独立 FP32 抽样输出和 LSE 校验。相对 R4 正常分派的几何平均 **0.7021×**，D64／D96／D128 分别为 **0.5937×／0.7317×／0.7968×**。最快的候选场景为 **0.9926×**，本版紧凑分块停止推进。 [完整时延和样本](prefill-compact-causal-screen.json)

D256 静态 SplitKV 程序化依赖启动已完成 14 场景 A/B/A。每个请求的输出和 LSE 均通过独立 FP32 校验，14 组输出全部与 R4 逐位一致。总体 **0.9995×**，12 个静态 D256 目标形状 **1.0006×**，两个分派对照 **0.9930×**。单场景最大收益为 B8 分页 4K 的 **1.0231×**。这轮没有单独采集 CUDA Graph 依赖边或 kernel 重叠，因此结果只说明该候选在筛选中没有稳定的整体收益，暂不纳入联合版本。 [Decode 完整对照](decode-pdl-combine-screen.json)

R4/R5/R5/R4 直接复测完成。8 个 Prefill 和 4 个 Decode 场景的四组输出全部逐位一致。启用 D96 MHA 滑窗 QK lookahead 的 512／2K／8K 分别为 **1.0344×／1.2050×／1.1542×**，三个点几何平均 **1.1289×**。五个未启用的 Prefill 对照为 **0.9991×**，四个 Decode 对照为 **1.0017×**。这 12 个直接对照没有复现 R5 两个阶段在全量轮次之间的普遍下降。全量轨迹保留原实测，不能据此替换 285 个场景的结果。只按已验证三点贡献估计，等权总体收益约 **0.11%**。 [直接复测](r4-r5-controlled-screen.json)

Decode 新增固定 token 块的 SplitKV 候选。每个 CTA 只处理一个 128 或 256 token KV 块，通过一次 softmax 计算该块输出和 LSE，并重用 R4 的按行并行合并核。输出部分量和 LSE 保持 FP32。D64／D128／D256、连续和分页、两档 token 块的 12 组 SM120 cubin 已离线编译。GPU 1 已排入 24 个归档场景，覆盖 B1／B8、512／4K，两档候选都要求逐请求 FP32 输出和 LSE 校验。 [候选内核](sm120-decode-single-tile-split.py)

D96 驻留拆分完成，五个候选各 11 场景均逐位一致并通过独立 FP32 输出和 LSE 验证。仅折叠 DMA 时，三个 MHA 滑窗点几何平均 **1.1642×**，另外八个对照 **0.9998×**。单独提高共享内存 carveout 时，三个目标点 **1.0000×**。加入 carveout 或改变寄存器编译目标的两个折叠版分别为 **1.1638×／1.1636×**。2K 计数器确认仅折叠 DMA 已从 160 线程、190 寄存器/线程降至 128 线程、162 寄存器/线程，驻留上限由 1 增至 2 CTA/SM，Tensor pipe 活跃度由 **57.84%** 增至 **74.99%**。独立源码副本已把单级搬运的折叠方案扩到 D64／D192／D256 的部分 CTA tile，仅用于 54 个归档 Prefill 形状的独立筛选，等待各头维 GPU 冒烟和 A/B/A。 [拆分结果](prefill-d96-occupancy-ablation.json) [跨头维补丁](patch-prefill-fold-dma-wide.py)

固定 token 块 Decode 的 128-token 版完成 24 场景逐请求输出和 LSE 校验，相对 R4 几何平均 **1.1404×**。D64、D128、D256 分别为 **1.2535×／1.2064×／0.9807×**。D64/D128 的 16 个目标点均提速，B8 D64 连续 4K 为 **1.9777×**。256-token 版在 D64/D128 的 16 点为 **1.1205×**，D256 的八点均在 GPU 启动时申请 139,264 B 共享内存并被拒绝，设备上限为 101,376 B。首轮因此中止，随后补测相同的末轮 R4 对照，末轮附近有 Prefill 实验调度，结果用于候选筛选。已建立正常接口副本，限定 128-token 版进入 B1/B8、D64/D128、连续或 256 分页、512/4K 的 BF16 单 token GQA；排队包含 16 个启用场景、三个邻近对照及各自的变长留出。 [原始对照与失败记录](decode-single-tile-split-screen.json) [正常接口补丁](patch-decode-single-tile-dispatch.py)

另实现 32K 和混合长度 Decode 候选，空分片只写负无穷 LSE，跳过 QK 和 PV。D64/D128 的 256-token 分块离线资源分别为 40,960 B、73,728 B，D256 所需共享内存仍超限。GPU 1 已排入 24 个连续与分页场景，覆盖 4K 对照、均匀 32K 和混合长度。 [长上下文候选](sm120-decode-single-tile-split-long.py)

跨头维 DMA 折叠筛选已完成 D64 和 D192 各 18 个 Prefill 场景，全部与 R4 逐位一致并通过独立 FP32 输出和 LSE 校验。D64 为 **0.9851×**，D192 为 **1.0074×**；D192 最快点为 2K GQA 1024 滑窗 **1.0507×**。D64、D192 的原版末轮相对首轮分别为 1.0363×、1.0042×，当前证据支持保留 D96 已验证配方。D256 仍在跑。 [D64 对照](prefill-fold-dma-d64-screen.json) [D192 对照](prefill-fold-dma-d192-screen.json)

R6 源码暂存了 R4 基础上的 D96 DMA 折叠与正常接口固定块 Decode，等两类对照结果确认合入范围。全量 runner 使用同一物理 GPU 1 锁覆盖全部六个 Prefill／Decode 计时段，另记录每段的 SM／显存频率、温度、功耗和 P-state。计时继续使用每组 13 次 CUDA Graph 样本、前后冻结原版及同一批 285 个归档用例。 [R6 复测脚本](confirm-weave-r6.sh)

跨头维 DMA 折叠的 D256 也已完成 18 点，全部逐位一致，几何平均 **1.0081×**。原版末轮较首轮快约 2.6%，最快候选点为 D256 MQA 512 滑窗 **1.0313×**。D64、D192、D256 共 **54 点**的整体结果为 **1.0001×**，暂不进入 R6。 [D256 对照](prefill-fold-dma-d256-screen.json)

固定 128-token 块 Decode 已完成正常接口 A/B/A。38 个场景的每个请求均通过独立 FP32 输出和 LSE 校验。32 个启用点相对 R4 为 **1.2714×**，其中 16 个归档点 **1.2709×**，16 个变长留出 **1.2719×**，连续与分页分别 **1.3578×／1.1905×**。六个分派对照逐位一致，计时 **1.0188×**；启用点原版末轮较首轮慢 **6.41%**，所以以本轮作为晋级证据，阶段收益仍看同卡全量。R6 合入这组 D64/D128 正常接口分派及验证通过的 D96 DMA 折叠，285 场景已排队。另排入新旧主核和合并核的 Nsight Compute 对照，以实测 CTA 网格和内存计数器核对 B8 连续 D64、B1 分页 D128 的增益来源。 [正常接口复测](decode-single-tile-dispatch-screen.json) [硬件计数脚本](ncu-single-tile-dispatch.sh)

256-token 长上下文候选完成 24 点对照和逐请求 FP32 输出、LSE 校验。相对 R4，整体 **1.0805×**，8 个均匀 32K 点 **1.0865×**，8 个从 64 到 32768 区间采样的混合长度点 **1.0796×**。两个原版对照的总体差异约 0.04%。收益集中在 B1，D64 分页均匀 32K／混合长度分别为 **1.5314×／1.3330×**；D128 分页 B1 分别为 **1.1988×／1.2085×**。新建 R6 之后的接口筛选，覆盖 B1 D64 连续与分页、B1 D128 分页目标及相邻对照，使用 12 个归档点加 12 个变长留出。R6 全量开始后保持源码冻结，本项待独立复测。 [32K 筛选](decode-single-tile-long-screen.json) [正常接口补丁](patch-decode-single-tile-long-dispatch.py)

新增四 query head 的 SIMD SplitKV 筛选。每个 CTA 继续共用同一块 K/V，直接计算四个 GQA query head 的 FP32 QK、softmax 和 PV，复用 R6 的按行合并。D64/D128、64/128 token 和连续/分页八种 SM120 cubin 均已离线编译，主 CTA 分配共享内存 **512–2,048 B**。GPU 筛选将以 R6 正常接口为对照，覆盖 16 个归档场景，记录数值误差和 A/B/A 时延。离线寄存资源与去补齐说明只用于选择待测候选。 [SIMD 候选内核](sm120-decode-simd-split.py)

Prefill 新增 TMA 读取的 L2 保留提示。在 R6 独立源码副本中分别对 K、K/V 启用 evict-last，覆盖 dense K/V 专用 warp、QK 流水及折叠 DMA 的三处 TMA 调用。分块、搬运同步和在线 softmax 保持原样。SM120 的策略生成指令已用镜像外 CUDA 13.1 ptxas 离线编译，完整 CuTe kernel 与数值仍待 GPU 冒烟。筛选使用 45 个归档点，覆盖五档头维、512/2K/8K 以及 global、causal 和 1024 滑窗。 [L2 保留补丁](patch-prefill-kv-l2-retention.py)

R6 原版首轮两阶段已结束。主卡 P0 采样中 Prefill A1、Decode A1 的 SM 频率中位数分别为 2317 和 2422 MHz，阶段 1 的候选中途采样中位数为 2422 MHz，均维持 12481 MHz 显存频率。候选温度中位数中途为 58°C，Prefill A1 为 39°C。这些是整段 1 秒轮询统计，只用于检查计时条件，未用来换算单场景性能。

新增 B32/B128 Decode 固定块候选。D64/D128 用 256-token、D256 用 128-token 分片，复用 R6 固定块主核；合并核每 CTA 处理 2 或 4 个 query/head 输出，各行仍独立进行 FP32 权重归一化与归约。目标是减少高批次的合并 CTA 数。D64/D128/D256、2/4 行和 512/4K 的 12 组合并核已离线编译并检查共享内存分配。GPU 1 已排入连续、分页共 24 个归档场景，使用 R6 正常接口对照并逐请求校验 FP32 输出及 LSE。 [多行合并候选](sm120-decode-batched-split.py)

R6 已跑完固定 285 场景，当前为最佳全量候选。相对冻结 PR3109，Prefill 165 点 **1.0164×**，Decode 120 点 **1.0756×**，等权几何平均 **1.0456×**。两个原版臂全部逐位一致，候选 Prefill 161 点、Decode 98 点逐位一致，其余通过独立 FP32 抽样。16 个固定块 Decode 归档点为 **1.3207×**，对末轮原版仍为 **1.3176×**；Decode 三组 SM 频率中位数均为 2422 MHz。Prefill 候选与末轮原版也同为 2422 MHz，此对照为 **1.0048×**，D96 MHA 滑窗 512／2K／8K 三点为 **1.1636×**。六组原始日志与归档 ID、13 次样本和发布指标均已独立核对，两条 R6 曲线测点已同步到实时 Dashboard。 [R6 全量数据](phase-pair-r6.json) [R6 独立审计及频率记录](phase-pair-r6-audit.json)

固定块 Decode 的 Nsight Compute 冷缓存归因显示，B8 D64 连续 4K 的主核网格从 232 增至 2048 CTA，寄存器从 144 降至 72 个/线程，取消了独立 prepare scheduler launch。主核 profiler 时长从 **49.984 降至 48.000 µs**，B1 D128 分页 4K 的主核为 **11.008 µs**，两版相同。默认清缓存的 profiler 采样不能解释热缓存 CUDA Graph 的全部增益，已安排应用重放、保留缓存并预热五次的计数器对照。 [冷缓存计数](decode-single-tile-dispatch-ncu.json) [Nsight Compute 重放与缓存](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

32K 正常接口验证首轮在进入算子前被留出输入生成器的容量白名单拦截。归档 loguniform 的 32768 指采样分布上限，B1 实际 dense／paged 分配容量分别是 603／768 token，B8 是 26223／26368 token。已移除生成器的固定容量假设，并让独立候选按实际容量覆盖已验证的 B1 短尾与 32K 形状。原失败日志保留，新版重新排队。

D256 256-token 固定块改为每次处理 64 个头维分量。QK 的四段共享 FP32 分数累加器，PV 按四段输出，复用原固定块的 FP32 行合并。D256 的连续／分页和 512／4K／32K 共六组 SM120 cubin 已离线通过，主核共享内存从旧实现的 139,264 B 降至 **40,960 B/CTA**，低于 GPU 1 的 101,376 B 硬件上限。仍需 GPU 数值与性能验证。冒烟后以 R6 正常接口为对照，覆盖 B1/B8/B32 连续与分页的 24 个归档场景。 [D256 分段内核](sm120-decode-d256-sliced-split.py)

固定块 Decode 的热缓存 profiler 归因已完成，采用应用重放、五次预热、保留 GPU 缓存。B8 D64 连续 4K 的主核 **36.160 → 19.360 µs**，L2 sector 命中率 **98.92% → 99.02%**，并消除原版 **4.128 µs** 的调度准备 kernel；该组 profiler 内核时长之和 **44.576 → 23.168 µs**。B1 D128 分页 4K 的主核 **8.480 → 7.008 µs**，合并均为 **3.648 µs**。正式阶段时延沿用不带 profiler 的 CUDA Graph A/B/A。 [热缓存硬件计数](decode-single-tile-dispatch-warm-ncu.json)

四头 SIMD 分片的两个候选均跑完 16 点并通过逐请求 FP32 输出及 LSE。相对首轮 R6，64／128 token 候选整体为 **0.5082×／0.5443×**，两者最快点均不足 0.684×。末轮原版等 GPU 锁超时，保留首轮筛选，当前实现停止推进。D256 分段内核的 CPU 数学审计另覆盖连续／分页各十档长度（含零长度、跨页尾部与 32K），相对独立 FP32 的最大输出误差 **0.001143**，最大 LSE 误差 **9.54e−7**。该审计不代替 GPU 复测。 [SIMD 首轮对照](decode-simd-split-screen-incomplete.json) [D256 CPU 审计](decode-d256-sliced-math-audit.json)

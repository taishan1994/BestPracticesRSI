# Kimi-Linear Decode Megakernel

[项目经验](../../knowledge/confirmed/kimi-linear-decode-sm120.md)记录默认版本选择、有效的 MLA 优化、未晋级的驻留与 KDA 试验，以及复测和验收边界。

## 归档结论

| 测量 | R184 | R223 |
| --- | ---: | ---: |
| KernelBench 原版评分器，本地单轮 | **36.9546×** | 29.9839× |
| 控制计时试次间 L2 残留，五轮平均 | **32.8955×** | 28.9684× |
| 五轮平均延迟，2k / 8k / 16k | 0.316 / 0.375 / 0.400 ms/步 | 0.316 / 0.374 / 0.398 ms/步 |

两个冻结版本均通过正确性检查，三个上下文窗口各满足一步一次 GPU kernel 启动。R184 的平均倍率主要受每轮 PyTorch baseline 用时影响。两版的绝对延迟接近，原版本地单轮最高分仍待官方同环境复测。 [五轮复测](runs/final-validation/README.md)

复现使用 Linux、Docker、CUDA GPU 容器支持和兼容的 RTX PRO 6000 Blackwell GPU。默认镜像摘要与测量时一致，需要本机已有该镜像。也可用 `KLD_IMAGE` 指定兼容的本地镜像，并按输出日志记录实际镜像。

```bash
bash reproduce.sh r184 GPU-UUID original
bash reproduce.sh r223 GPU-UUID l2
```

将 `GPU-UUID` 换成分配给实验的空闲 GPU。脚本从固定上游提交下载七个评分文件，验证校验和，按归档的源码和编译配置重建候选，再执行正确性与评分。离线运行可用 `KLD_FIXTURE_DIR` 指向本地评分文件目录。设置 `KLD_PREPARE_ONLY=1` 可仅核验源码、评分文件与候选生成结果。 [固定评分文件清单](fixture.sha256)

重建会记录本次产物的 SHA-256。编译路径等构建差异可能改变二进制摘要，归档同时保留原始测量产物的摘要与可核验的源码清单。

经验记录包括逐轮同机重测基线、同时保存绝对延迟和倍率、对两侧使用一致的 L2 扫描，以及将频率样本与实际计时窗口对齐。一步一次启动独立通过 Nsight Systems 核验。 [外部榜单复现实践](../../knowledge/methodologies/external-kernel-score-reproduction.md) · [CUDA 启动核验](../../knowledge/methodologies/cooperative-decode-launch-audit.md)

## 实验目标

目标是在 KernelBench Mega 对应板上超过当前公开第一。RTX PRO 6000 榜的公开标杆为 36.655×，2,048 / 8,192 / 16,384 初始上下文的延迟显示值为 0.157 / 0.166 / 0.176 ms/step。使用公开规则和参考实现，独立编写候选。 [评测规范](https://github.com/Infatoshi/kernelbench.com/blob/master/benchmarks/mega/SPEC.md) · [公开成绩](https://kernelbench.com/runs/rtxpro6000/20261118_150415_agy_gemini-4-neon-xhigh_02_kimi_linear_decode)

## 实验协议

[任务卡](task.yaml) 固定参考版本、测试硬件及证据门槛。[运行脚本](benchmarks/run-scoped.sh) 用镜像摘要、GPU UUID 和进程隔离限制实验范围。GPU 3 是 RTX PRO 6000 Blackwell Server Edition。该卡的绝对时间和主机配对基线单独记录。正式超榜结论需以同一榜单硬件及评分环境复测。

R0 运行评测原始优化 PyTorch 基线。R1 使用[自写 INT4 投影](benchmarks/packed_gemv.py)筛选融合反量化和 GEMV 的收益。该阶段保留原始的 MLA 历史投影和 MoE 路径，包含多次 kernel launch。后续需要合并 MoE 与状态更新，并在通过正确性时直接验证每步启动次数。

## 当前测量

R184 与 R223 分别完成五轮 GPU 0 配对复测，平均加速比分别为 32.8955× 和 28.9684×。三档绝对延迟接近。每个计时试次前，两侧都扫描 512 MiB 显存。 [五轮最终复测与频率核对](runs/final-validation/README.md)

| 轮次 | 2k ms/步 | 8k ms/步 | 16k ms/步 | 同轮配对倍率 |
| --- | ---: | ---: | ---: | ---: |
| [R0 原版 PyTorch 基线](runs/r0/baseline.json) | 13.091 | 13.104 | 13.165 | 1.0000× |
| [R1 INT4 投影](runs/r1/diagnostic-benchmark.log) | 11.967 | 12.041 | 11.977 | 0.9884× |
| [R2 索引 MoE](runs/r2/diagnostic-benchmark.log) | 7.635 | 7.711 | 7.667 | 1.6170× |
| [R3 压缩 MLA](runs/r3/diagnostic-benchmark.log) | 5.929 | 5.958 | 5.986 | 1.8551× |
| [R6 单次启动 KDA](runs/r6/diagnostic-benchmark.log) | 4.949 | 4.964 | 4.979 | 2.2056× |
| [R7 单次启动 MoE](runs/r7/diagnostic-benchmark.log) | 1.889 | 1.952 | 2.501 | 5.4437× |
| [R9 前三层协作启动](runs/r9/diagnostic-benchmark.log) | 1.784 | 2.223 | 2.769 | 5.7764× |
| [R12 分片压缩 MLA](runs/r12/diagnostic-benchmark.log) | 2.229 | 2.266 | 2.257 | 5.5693× |
| [R13 MLA 保留 INT4 存储](runs/r13/diagnostic-benchmark.log) | 1.814 | 1.487 | 1.457 | 6.4781× |
| [R14 PyTorch 2.11 复测 R13](runs/r13/benchmark-torch211.log) | 1.869 | 1.893 | 2.232 | 5.3173× |
| [R16 四层单次启动](runs/r16/benchmark.log) | 1.725 | 1.865 | 1.992 | 6.6682× |
| [R19 三 CTA 驻留配置](runs/r19/benchmark.log) | 1.528 | 1.677 | 1.825 | 5.9131× |
| [R20 并行 MLA 归一化](runs/r20/benchmark.log) | 1.181 | 1.217 | 1.245 | 7.9632× |
| [R21 成对 BF16 解包](runs/r21/benchmark.log) | 1.163 | 1.195 | 1.226 | 9.4036× |
| [R22 多 warp 合并分片](runs/r22/benchmark.log) | 1.180 | 1.209 | 1.236 | 8.4960× |
| [R23 组合复验](runs/r23/benchmark.log) | 1.165 | 1.194 | 1.219 | 9.7025× |
| [R25 MoE Tensor Core](runs/r25/benchmark.log) | 0.865 | 0.892 | 0.922 | 13.5642× |
| [R26 并行路由](runs/r26/benchmark.log) | 1.083 | 1.101 | 1.143 | 11.0343× |
| [R27 稠密投影 Tensor Core](runs/r27/benchmark.log) | 0.567 | 0.594 | 0.628 | 20.9081× |
| [R30 宽 KDA 更新](runs/r30/benchmark.log) | 0.630 | 0.670 | 0.705 | 15.6809× |
| [R31 INT4 字节交错](runs/r31/benchmark.log) | 0.774 | 0.815 | 0.848 | 12.2598× |
| [R33 Tensor Core 与并行路由](runs/r33/benchmark.log) | 0.643 | 0.687 | 0.722 | 16.8561× |
| [R36 约束寄存器数](runs/r36/benchmark.log) | 0.657 | 0.695 | 0.720 | 17.9335× |
| [R37 稠密 MMA 展开减为 2](runs/r37/benchmark.log) | 0.699 | 0.741 | 0.772 | 16.5879× |
| [R38 保留原路由并限制寄存器](runs/r38/benchmark.log) | 0.556 | 0.582 | 0.607 | 20.9370× |
| [R39 并行路由、共享内存 Top-8](runs/r39/benchmark.log) | 0.466 | 0.496 | 0.519 | 26.3089× |
| [R40 Warp Top-8](runs/r40/benchmark.log) | 0.626 | 0.658 | 0.691 | 21.3448× |
| [R41 分组仿射 MMA](runs/r41/benchmark.log) | 0.650 | 0.682 | 0.716 | 15.7859× |
| [R42 共享 Top-8 约束寄存器](runs/r42/benchmark.log) | 0.474 | 0.504 | 0.529 | 20.6743× |
| [R44 MoE 输出与残差融合](runs/r44/benchmark.log) | 0.573 | 0.612 | 0.642 | 16.3190× |
| [R45 Gate/up 与激活融合](runs/r45/benchmark.log) | 0.701 | 0.735 | 0.768 | 16.5549× |
| [R47 KDA 投影规约与状态更新融合](runs/r47/benchmark.log) | 0.552 | 0.584 | 0.609 | 20.9699× |
| [R48 默认构建复验](runs/r48/benchmark.log) | 0.473 | 0.504 | 0.535 | 24.1609× |
| [R49 量化参数按 tile 重排](runs/r49/benchmark.log) | 0.475 | 0.508 | 0.541 | 22.3862× |
| [R55 稠密 BF16 MMA 的 16 个输出权重行](runs/r55/benchmark.log) | 0.464 | 0.496 | 0.529 | 24.6464× |
| [R56 稠密与专家 BF16 MMA 都用 16 个输出权重行](runs/r56/benchmark.log) | 0.458 | 0.483 | 0.514 | 25.4800× |
| [R57 16 个输出权重行与向量读取](runs/r57/benchmark.log) | 0.452 | 0.475 | 0.507 | 26.6017× |
| [R60 向量读取仅使用全局缓存](runs/r60/benchmark.log) | 0.454 | 0.482 | 0.515 | 25.6114× |
| [R61 默认构建复验](runs/r61/benchmark.log) | 0.451 | 0.477 | 0.508 | 20.1957× |
| [R63 128 元素 K 分片](runs/r63/benchmark.log) | 0.513 | 0.547 | 0.572 | 22.5135× |
| [R64 128 位权重加载](runs/r64/benchmark.log) | 0.471 | 0.499 | 0.534 | 24.7769× |
| [R65 KDA 双条带](runs/r65/benchmark.log) | 0.443 | 0.469 | 0.501 | 27.0361× |
| [R67 128 位读取与驻留约束](runs/r67/benchmark.log) | 0.455 | 0.487 | 0.508 | 28.6942× |
| [R68 默认入口复验 R65](runs/r68/benchmark.log) | 0.433 | 0.464 | 0.495 | 21.5223× |
| [R70 Warp 双调排序](runs/r70/benchmark.log) | 0.420 | 0.449 | 0.482 | 27.6042× |
| [R71 Warp MLA softmax](runs/r71/benchmark.log) | 0.433 | 0.459 | 0.485 | 21.3372× |
| [R72 当前版本复验 KDA 多 CTA 递归](runs/r72/benchmark.log) | 0.438 | 0.469 | 0.498 | 26.3335× |
| [R74 线程块内完成 Top-8](runs/r74/benchmark.log) | 0.400 | 0.431 | 0.462 | 28.9394× |
| [R75 双调排序与 MLA warp softmax](runs/r75/benchmark.log) | 0.408 | 0.438 | 0.458 | 23.5855× |
| [R76 原生 warp 最大值归约选专家](runs/r76/benchmark.log) | 0.396 | 0.428 | 0.458 | 28.6886× |
| [R77 线程块内双调排序与 MLA warp softmax](runs/r77/benchmark.log) | 0.395 | 0.428 | 0.452 | 26.3830× |
| [R78 本地原生归约路由与 MLA warp softmax](runs/r78/benchmark.log) | 0.385 | 0.415 | 0.441 | 29.0811× |
| [R79 在选专家后并行计算路由权重](runs/r79/benchmark.log) | 0.387 | 0.417 | 0.443 | 30.0631× |
| [R81 默认入口复验 R78](runs/r81/benchmark.log) | 0.394 | 0.425 | 0.450 | 28.8027× |

PyTorch 2.11 的三次独立基线复测在 2k、8k、16k 的中位数依次为 14.191、14.180、14.238 ms/步。范围分别为 12.298–14.574、12.222–14.564、12.313–14.240 ms/步。R14 自带同轮配对基线 9.826、9.844、12.277 ms/步。倍率按同轮分母计算，独立重复用来观察主机条件带来的波动。 [独立重复 1](runs/r15/baseline-1.json) · [独立重复 2](runs/r15/baseline-2.json) · [独立重复 3](runs/r15/baseline-3.json)

R1 的严格检查停在参考实现的 attention-sensitive 路由间隔自检。R2、R3 通过计时脚本的逐形状输出门禁，完整正确性与单启动条件仍待验证。R4/R5 是[独立协作式投影](benchmarks/cooperative_projection.cu)，合并 q/k/v/g 的热循环结果为 [49.208 → 32.813 µs](runs/r5/cooperative-projection.log)。下一阶段将这一投影与 KDA 递归更新、输出投影放进同一个协作 grid，再推进 MLA 与 MoE 的阶段融合。

[Nsight Systems 记录](runs/r5/cooperative-profile.log)包含 1,206 个实际 GPU kernel 对应 6 组各 201 次投影调用，覆盖标量和向量读取版本。这验证了投影阶段的一次启动。下一阶段仍需分别验证完整 KDA 层及最终四层的启动计数。

R7 与 R9 的[八种子交错复测](runs/r11/prefix-pair.json)表明，合并前三层在 2k 快 3.0%，在 8k 和 16k 分别慢 13.6% 和 10.5%。R13 从 R7 继承原生 KDA 和 MoE，移除 MLA 全矩阵物化，并保留 R9 作为最终协作启动的结构原型。R13 在 PyTorch 2.11 的[原版完整 check.py](runs/r13/check-torch211.log)通过。最小输出余弦为 0.9879。PyTorch 2.14 的[参考自检](runs/r13/check.log)报告路由间隔 0.023，未到 0.025。当前仍需完成整步单次启动和同榜环境复测。

官方 Mega 公开记录把榜首定位到 tetra GPU 0，并把该榜板卡标为 RTX PRO 6000 Blackwell（SM120）。Mega 的这份成绩记录未列出更具体的 GPU SKU。作者另外明确注明 Hard 测试使用 96 GB Workstation 版；不同题库的硬件记载单独保留。 [Mega 运行记录](https://github.com/Infatoshi/kernelbench.com/blob/master/benchmarks/mega/DEVLOG.md) · [Hard 硬件说明](https://huggingface.co/datasets/Infatoshi/kernelbench-hard-problems)

R16 已在本机通过[原版完整正确性检查](runs/r16/check.log)。同一个四层协作 kernel 完成 KDA、MLA、MoE 和状态写回，Nsight 在三档回放的 48 步中只捕获 [48 次同名 kernel](runs/r16/launch-count.csv)。R19 的绝对时间下降来自驻留 CTA 上限变化，R16 和 R19 各自使用同轮 PyTorch 基线。基线波动解释了 R19 的倍率相对降低。

当前 CUDA 源码及显式编译变体的运行入口见 [run-native-decode.sh](benchmarks/run-native-decode.sh)。默认选项 `redux-expert-l2-mla-direct-local` 保留 16 行 KDA 状态暂存，并在长档启用 BF16 直写及块内归一化。复现 R182 时显式指定 `redux-expert-l2-kda-state-registers`，复现 R140 时指定 `redux-expert-l2-specialized-kda-reduce`。脚本核验固定上游文件，保存源码哈希和编译选项，并在独立容器内运行原版 check.py 与 benchmark.py。

R23 的[源文件哈希](runs/r23/source-sha256.txt)、[原版正确性输出](runs/r23/check.log)和[运行时实际发射数](runs/r23/profile.log)来自同一个组合候选。继续优化的主要目标是完整 KDA+MoE 阶段的权重读取和计算密度。当前账号的 [Nsight Compute 探测](runs/r20/ncu.log)未获得硬件计数器权限，阶段归因使用 GPU 时间戳和 Nsight Systems。

R25 与 R27 在 MoE 和稠密投影中使用原生 BF16 MMA。INT4 权重仅在加载时重排字节，kernel 内按原有分组参数反量化。R30 的[实际发射轨迹](runs/r30/profile.log)显示 103 寄存器/线程、376 个块，每 SM 实际驻留两个块。R28 的初次启动与脚本同步相撞，未发射 kernel；R33 从版本化运行脚本重新启动并留下原始证据。

[R35 配对诊断](runs/r35/paired.json)确认了 R31 的字节交错布局在三档分别慢约 23%、23%、22%。R36 把寄存器从 103 降至 80，但栈从 32B 增至 48B，三档绝对时间未取得一致收益。[原始资源信息](runs/r36/registers.log)

R39 将并行路由 logits 先收集到 CUDA 共享内存，再执行 Top-8。与扫描全局 scratch 的 R33 相比，三档绝对延迟改善约 27%–28%。三档各采样 16 步，Nsight 共记录 48 次整步 kernel。R40、R41 和 R42 均通过原版检查，三档原始时间均高于 R39。[原版正确性检查](runs/r39/check.log) · [实际发射记录](runs/r39/profile.log)

R43 用独立插桩二进制拆分 R39 的阶段。8k 档中三层 KDA 合计约 152 µs，四层 MoE 的 gate/up 与 down 投影合计约 128 µs。[分段时间戳](runs/r43/phases.json)

R44 和 R45 分别融合 MoE 残差与 MoE 激活。R46 在同一进程用八个种子交错测 R39 与 R45。三档 CUDA Event 中位数为 0.483 / 0.500 / 0.532 ms 和 0.713 / 0.730 / 0.764 ms，保留 R39。[原始配对数据](runs/r46/paired.json)

R47 将 KDA 输入投影的分片归约放入每个 head 的递归更新线程块，去掉一次网格同步。原版检查通过，三档绝对时间均高于 R39。[正确性日志](runs/r47/check.log)

R48 从当前默认入口重建并通过完整检查。三档比 R39 慢 1.5%–3.1%，R48 同轮 PyTorch 基线为 12.219 / 12.171 / 12.100 ms/步。[复验日志](runs/r48/benchmark.log)

R49 在加载时将 BF16 比例和偏置按输出 tile 重排，保留原始 INT4 权重。原版检查通过，与 R48 的三档绝对时延接近。[编译资源](runs/r49/resources.log)

R57 保留 BF16 激活，每个线程读取一个 32 位字以构造两行的权重寄存器。R58 用九个种子轮转三版的运行顺序，R57 较 R39 的三档 CUDA Event 中位数降低 4.4%、4.0%、3.7%。R57 的 Nsight 窗口覆盖三档各 16 步，只记录 48 次整步 kernel。[交错复测](runs/r58/paired.json) · [R57 编译资源](runs/r57/resources.log) · [实际发射记录](runs/r57/profile.log)

独立插桩的 R59 在 8k 档记录三层 KDA 合计约 159 µs、四层专家两段投影合计约 139 µs。阶段时钟和插桩条件不同，排序以 R58 无插桩配对为准。[R59 分段时间](runs/r59/phases.json)

R60 对 INT4 向量权重读增加 `ld.global.cg`，三档绝对时延略高于 R57，保留默认策略。 [PTX 缓存操作](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators)

R61 从默认入口复验 R57，原版检查通过，三档绝对用时相差 0.5% 以内。本轮 PyTorch 基线为 9.634 / 9.651 / 9.679 ms，R57 同轮基线为 12.767 / 12.659 / 12.665 ms。 [R61 计时](runs/r61/benchmark.log) · [R57 计时](runs/r57/benchmark.log)

R62 按三个 KDA、一层 MLA、四次专家 gate/up 和 down 的投影形状，读取 226,034,176 个逻辑 INT4 权重与量化参数字节。31 次 CUDA Event 中位数为连续读 152.896 µs、分段读 156.576 µs、12 段各同步一次 211.808 µs。48 次空网格同步为 41.888 µs。连续读的逻辑速率约 1.48 TB/s，这组对照只执行读流、异或和少量写回。NVIDIA 标注 Server Edition 1,597 GB/s，Workstation Edition 1,792 GB/s。 [同卡读流证据](runs/r62/stream.json) · [Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) · [Workstation Edition](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/)

R65 让每个 KDA head 的 256 个线程都参与状态更新，把递归矩阵按键行切成两条带，预测和输出均在该线程块内归约。R66 的四版本交错实验中，R65 在三档的 24 组配对样本均快于 R57，中位数分别改善 1.83%、1.57%、1.42%。128 元素 K 分片和 128 位加载版的配对中位数均高于 R57。用计时二进制回放三档各 16 步，Nsight 捕获 48 次整步 kernel。 [原版检查](runs/r65/check.log) · [配对数据](runs/r66/paired.json) · [发射记录](runs/r65/profile.log)

R67 将 R64 的寄存器数从每线程 86 限至 80，栈从 32 B 增至 40 B，三档绝对延迟高于 R65。R67 同轮 PyTorch 基线为 13.778 / 12.861 / 15.015 ms/步，R65 对应为 12.615 / 12.765 / 12.783 ms/步。 [R67 编译资源](runs/r67/resources.log) · [同轮分母](runs/r67/benchmark.log)

R68 从默认入口重建，编译产物的 SHA-256 与 R65 一致，原版检查通过。三档基线为 9.964 / 9.973 / 10.002 ms/步。 [二进制校验](runs/r68/binary-sha256.txt) · [默认复验日志](runs/r68/benchmark.log)

R69 在 40 个同步点记录 376 个线程块的代表线程时间。在 8k，前三层 MoE 路由完成的中位等待约 12.7 µs，最后到达到中位放行约 0.8 µs。R70 用单 warp 双调排序替换单线程选取，R73 的同位置等待约 6.4 µs。R74 让各 CTA 在本地计算同一批专家和权重，去掉每层 Top-8 后的一次网格同步。 [R69 同步记录](runs/r69/grid-spans.json) · [R73 对照](runs/r73/grid-spans.json) · [R74 整步计时](runs/r74/benchmark.log)

R78 合并 CTA 内原生归约路由与 MLA warp softmax。R80 六版本同进程轮转，每档 12 个独立种子，R78 的 36 个配对样本均快于 R65。三档 CUDA Event 中位数从 0.443 / 0.461 / 0.494 ms 降至 0.394 / 0.411 / 0.438 ms。R79 首轮倍率更高，R78 的绝对计时和交错中位数三档均更短。 [六版本配对](runs/r80/paired.json) · [R78 同轮分母](runs/r78/benchmark.log) · [R79 同轮分母](runs/r79/benchmark.log)

R81 从默认入口复验，产物 SHA-256 与 R78 一致。原版检查通过，Nsight 对该二进制的 48 步只捕获 48 次整步 kernel。 [默认复验](runs/r81/benchmark.log) · [校验和](runs/r81/binary-sha256.txt) · [发射记录](runs/r78/profile.log)

## GPU 0 同卡复测

GPU 0 为 RTX PRO 6000 Blackwell Server Edition。用 `KLD_GPU_SLOT=0` 选择测试卡。GPU 3 上的筛选单独保留。[GPU 0 运行配置](runs/r90/runtime.txt) · [GPU 3 默认对照](runs/r87/benchmark.log)

| GPU 0 轮次 | 2k ms/步 | 8k ms/步 | 16k ms/步 | 同轮配对倍率 |
| --- | ---: | ---: | ---: | ---: |
| [R90 默认 64 token 分块](runs/r90/benchmark.log) | 0.395 | 0.427 | 0.454 | 27.1186× |
| [R91 32 token 分块](runs/r91/benchmark.log) | 0.396 | 0.437 | 0.470 | 23.0125× |
| [R92 128 token 分块](runs/r92/benchmark.log) | 0.400 | 0.417 | 0.446 | 30.2323× |
| [R93 融合 KDA 递归准备](runs/r93/benchmark.log) | 0.393 | 0.431 | 0.456 | 23.6869× |
| [R94 融合 MoE 输出与残差](runs/r94/benchmark.log) | 0.528 | 0.559 | 0.584 | 19.2273× |

五个版本均通过原版检查。R97 同进程交错执行，每档 10 个种子。默认 64 token 分块的 CUDA Event 中位数为 0.388 / 0.405 / 0.432 ms/步。128 token 分块三档分别慢 2.40%、0.34%、1.25%。32 token 在 2k 快 0.25%，8k、16k 分别慢 2.29%、4.28%。保留 64 token 默认。[R97 配对原始数据](runs/r97/paired.json)

R99 用字节置换从同一个 32 位字中提取两行的 BF16 权重片段，并保留原反量化和累加顺序。R103 四版交错复测，R99 较 R90 分别快 0.96%、1.44%、1.16%，三档中位数 0.382 / 0.394 / 0.421 ms/步，24 个配对样本均更快。R99 的原版检查通过，该评分二进制在 Nsight 中三档各 16 步共 48 次整步 kernel。R100 重新分派 KDA 准备阶段后栈从 32 B 增到 176 B，三档慢 7.6%–7.9%。R101 将 MoE 的 gate/up 归约与激活留在线程块内，三档仍慢约 6%。[R99 原版评分](runs/r99/benchmark.log) · [R99 实际发射](runs/r99/profile.log) · [R102 静态审计](runs/r102/sass.json) · [R103 配对数据](runs/r103/paired.json)

R106 在 MLA query 投影中复用同一字节和分组参数，计算相邻两个 latent 值。R110 给固定 INT4 稠密投影权重添加 L2 驱逐优先级提示。R112 合并这两项与 R99 的字节置换。R113 对 R90、R106、R110、R112 做同卡交错对比，R112 对 R90 三档中位延迟分别下降 1.16%、1.00%、0.97%。R114 单独比较 R106 与 R112，每档八个种子，R112 的中位数为 0.380 / 0.397 / 0.423 ms/步，分别快 0.27%、0.62%、0.58%。R112 原版检查通过，实际 48 步共记录 48 次整步 kernel。L2 提示的结论来自整体延迟对照，硬件命中率未测量。[R112 评分](runs/r112/benchmark.log) · [R112 实际发射](runs/r112/profile.log) · [R113 四版配对](runs/r113/paired.json) · [R114 双版复验](runs/r114/paired.json)

R115 从默认入口重建。产物 SHA-256 与 R112 一致，原版检查通过，原版评分三档为 0.389 / 0.423 / 0.448 ms，配对基线为 12.408 / 12.279 / 12.375 ms，几何平均加速 **29.4596×**。正式超榜仍需在榜单等效环境复测。 [默认入口原版评分](runs/r115/benchmark.log) · [默认入口二进制校验](runs/r115/binary-sha256.txt)

R116 在 GPU 0 重测同字节量读流。连续读 153.440 µs，分段读 156.800 µs，加入 12 次网格同步后为 212.032 µs。合成读流的连续读逻辑速率约 1.473 TB/s。[GPU 0 读流证据](runs/r116/stream.json)

R117 用独立插桩复测当前默认候选。8k 档三层 KDA 相关区间合计从约 134.5 降至 133.1 µs。四层 MoE 的 gate/up、激活与 down 合计从约 121.5 降至 118.8 µs。MLA 分块 Attention 约 20.9 µs。阶段统计用于评估剩余瓶颈，最终延迟采用原版无插桩评分。 [旧默认分段](runs/r98/phases.json) · [新默认分段](runs/r117/phases.json)

R118 给专家 INT4 权重的读操作增加 `L2::evict_first`，维持固定投影较高的保留优先级。GPU 0 的 R122 四版交错对比中，R118 对 R115 三档中位数分别降低 16.33%、11.73%、3.84%，24 个配对样本均胜出。原版检查通过，R118 的实际发射为 48 步各一次。R121 额外提高固定共享专家的保留优先级后三档慢于 R118。 [R118 评分](runs/r118/benchmark.log) · [R118 发射](runs/r118/profile.log) · [R122 配对](runs/r122/paired.json)

独立插桩 R127 显示，8k 下三层 KDA 相关区间从 133.1 降至 94.8 µs，四层 MoE 的 gate/up、激活和 down 合计从 118.8 降至 113.9 µs。账面收益集中在固定投影所在的 KDA 区间，未采集硬件缓存命中率。[R127 阶段数据](runs/r127/phases.json)

R124 复用已验证的网格大小。R126 将 MLA 分片值的暂存改为 BF16，R130 进一步从 MMA 累加寄存器直接写 BF16，R131 在 12,288 token 时切换暂存表示。R132 的同进程复测中，R124 在 2k、8k 分别取得 0.318 和 0.350 ms/步，R131 在 16k 取得 0.394 ms/步。R131 的阈值前后连续三步测试覆盖两种随机种子、输出和所有状态字段。[R132 交错配对](runs/r132/paired.json) · [R131 连续解码检查](runs/r131/transition.json)

R135 为 FP32 与 BF16 分片分别编译完整的 CUDA Decode，逐步按实际历史长度选择一个入口。R136 中对 R124 的 16k 中位数降 2.97%，R138 中降 4.34%。两轮 2k、8k 的中位数差异均在 1.5% 内。Nsight 记录三档各 16 次整步发射，到了 16k 窗口才切换至 BF16 分片入口。跨 12,288 token 测试最低余弦相似度为 0.99927。R137 对 BF16 暂存添加低保留优先级，没有延续整体收益。[R135 发射窗口](runs/r135/profile.log) · [阈值状态检查](runs/r135/transition.json) · [R136 配对](runs/r136/paired.json) · [R138 配对](runs/r138/paired.json)

R140 在 KDA 递归块内归约输入投影分片，少一次全网格同步。相对 R135，首轮 R142 的三档中位延迟分别下降 1.69%、下降 0.51%、上升 0.17%。交换先运行的候选后，R143 三档中位延迟下降 1.34%、1.85%、2.68%，共 24 个配对样本均快，绝对中位数为 0.307 / 0.339 / 0.375 ms/步。R140 的正式正确性检查、48 次真实启动与跨阈值连续状态检查均通过。[R142 配对](runs/r142/paired.json) · [R143 复验](runs/r143/paired.json) · [发射记录](runs/r140/profile.log) · [阈值状态检查](runs/r140/transition.json)

R144 使用默认入口重建，与 R140 的产物 SHA-256 一致。原版计时三档 0.309 / 0.364 / 0.393 ms/步，配对 PyTorch 基线 12.393 / 9.904 / 9.955 ms/步，报告倍率 30.2494×。R123 的单轮倍率达 35.2059×。各轮倍率受对应 PyTorch 基线波动影响，候选取舍使用同卡绝对延迟及交错复测。36.655× 榜首目标仍未达到。[R144 原版评分](runs/r144/benchmark.log) · [R144 产物校验](runs/r144/binary-sha256.txt) · [R123 原版评分](runs/r123/benchmark.log)

R145 对 KDA 每条带的前 16 行状态只读取一次，在寄存器保留衰减后的 FP32 值。四轮配对中，16k 对 R144 的中位延迟均有下降，幅度 0.90%–1.35%，短中档的收益会波动。8 行和 24 行在 R155 中均回退。额外预取的 R162 改善部分长档但拖慢短档。 [R147 配对](runs/r147/paired.json) · [R155 配对](runs/r155/paired.json) · [R158 配对](runs/r158/paired.json) · [R160 配对](runs/r160/paired.json) · [R163 预取配对](runs/r163/paired.json)

R161 默认重建后在 GPU 0 原版评分为 36.9367×，三档绝对延迟为 0.313 / 0.370 / 0.398 ms/步，PyTorch 基线为 13.260 / 13.244 / 13.234 ms/步。原版检查通过，重建二进制单独捕获 48 次整步发射。该单次本地倍率超过公开标杆的数值，榜单的宿主机和原版评分环境须单独对齐。KLD 的所有分析轨迹均来自本项目候选的本地捕获，公开榜单只提供目标数值。 [上游七文件校验](runs/r161/upstream-sha256.log) · [R161 原版评分](runs/r161/benchmark.log) · [R161 本地轨迹](runs/r161/profile.log) · [官方比较口径](https://raw.githubusercontent.com/Infatoshi/kernelbench.com/master/benchmarks/mega/SPEC.md)

R164、R165 与 R161 的二进制 SHA-256 一致。三次原版评分为 36.9367×、32.2355×、35.2302×，中位数 35.2302×。三档候选延迟范围分别为 0.305–0.313、0.363–0.370、0.389–0.398 ms/步。R161 跨 12,288 token 的连续六步检查中，所有输出与状态字段的最低余弦相似度为 0.99927。七个官方文件的本地摘要已逐个与固定上游 commit 的公开文件核对一致。 [R164 原版评分](runs/r164/benchmark.log) · [R165 原版评分](runs/r165/benchmark.log) · [R161 阈值验证](runs/r161/transition.json) · [固定上游摘要](runs/r161/upstream-manifest.sha256)

R166 在 MoE 路由里用 BF16 双元素加载，R168 保留标量加载并展开循环。两轮同卡交错测量确认 R166 三档均回退；固定 376 个线程块时回退 12.86%–16.38%。R168 的 16k 连续两轮快 0.99%–1.52%，8k 分别慢 1.49% 和 0.71%。两版在三档、两种注意力种子、连续三步的输出和有效状态均与 R161 逐元素相同。默认方案仍用 R161。 [路由优化诊断](runs/r166/diagnosis-after.md) · [同网格复验](runs/r171/paired.json) · [静态资源](runs/r170/sass.json)

R172 在 MoE 路由阶段用空闲线程块提前计算共享专家的 gate/up。三档正确性通过；同网格两轮的连续三步输出及有效状态均和 R161 逐元素相同。独立插桩的 12 个路由至 gate/up 窗口有 10 个缩短，整步配对的延迟变化方向没有复现，默认保持原调度。 [共享专家诊断](runs/r172/diagnosis-after.md) · [首次配对](runs/r173/paired.json) · [交换顺序复验](runs/r177/paired.json)

R182 重建默认入口，评分二进制与 R161 的完整 SHA-256 相同。原版检查通过，三档为 0.306 / 0.362 / 0.389 ms/步，配对本地评分 32.1829×。R183 按冻结 `shapes.py` 回放同一二进制，三个窗口分别记录 32、16、16 次整步 kernel，各步一次。 [默认重建评分](runs/r182/benchmark.log) · [64 步发射核验](runs/r183/launch-audit.json)

R184–R197 对照 BF16 成对归并、寄存器直写和线程块内归一化。16k 的归并局部区间从 10.800 降到 7.200 µs；直写分片区间从 34.208 降到 32.800 µs。组合版 R194 两轮配对的 16k 延迟分别下降 1.15%、上升 1.84%，当前保留 R182 默认。R184 本地单轮评分为 36.9546×，该轮候选绝对延迟比 R182 的本地原版评分更高。 [MLA 诊断](runs/r184/diagnosis-after.md) · [组合版 64 步核验](runs/r197/launch-audit.json)

R201 和 R202 将 MLA 的 BF16 分片按 64、128 列组织，修正寄存器成对写回偏移后均通过 16k 注意力门禁。相对直接父版，16k 配对延迟分别增加 0.61%、1.18%。R207 把两组注意力头安排在同一线程块，16k 相对 R182 增加 2.77%。三版均通过 12,288 和 32,768 token 边界上的多步状态对照。 [分组诊断](runs/r198/diagnosis-after.md) · [线程块排布诊断](runs/r207/diagnosis-after.md)

R210–R221 针对候选准备顺序执行独立容器复测。相同二进制各自分配权重和暂存时，16k A/A 差异为 1.785%；共用兼容的权重及暂存后，两种准备方向的 A/A 差异均约 0.02%。在共同存储下，R212 的 BF16 直写与块内归一化组合相对 R182 在 16k 两轮分别快 1.382%、1.523%，每轮八个种子均快。短中档差异不超过 0.09%。两处边界上的连续解码逐元素一致。同一评分二进制在冻结窗口 64 步均只启动一次融合 kernel，R212 成为本地运行默认。 [A/A 结果](runs/r213/a-a-summary.json) · [组合版配对](runs/r212/shared-storage-summary.json) · [发射核验](runs/r222/launch-audit.json)

R224 将长档驻留限制调到每 SM 三块，真实发射在 16k 达 564 块。固定 376 块时，相对 R223 的编译变体慢 3.189%；固定 R224 二进制，把网格从 376 抬到 564 后又慢 3.667%。关闭长档 KDA 状态暂存的 R232 仍为 376 块，16k 慢 0.406%。继续以 R223 为本地默认。 [驻留诊断](runs/r224/diagnosis-after.md) · [真实发射几何](runs/r229/launch-audit.json)

## 整数激活诊断

以下版本在整步 kernel 中动态量化激活，用来测量整数投影的成本与正确性余量。W4A16 排名保留原激活精度的候选。

| 轮次 | 2k ms/步 | 8k ms/步 | 16k ms/步 | 原版检查 |
| --- | ---: | ---: | ---: | --- |
| [R50 稠密整数投影](runs/r50/benchmark.log) | 0.620 | 0.659 | 0.694 | PASS |
| [R51 稠密与专家整数投影](runs/r51/benchmark.log) | 0.635 | 0.660 | 0.686 | PASS |
| [R52 专家整数投影](runs/r52/benchmark.log) | 0.558 | 0.590 | 0.620 | PASS |
| [R53 同一整数指令内处理激活高低位](runs/r53/benchmark.log) | 0.574 | 0.604 | 0.635 | PASS |
| [R54 原生 S8 MMA](runs/r54/benchmark.log) | 0.493 | 0.525 | 0.555 | PASS |

R50 在实际 SM120 二进制中使用 S8 IMMA，整步 kernel 每线程 138 个寄存器。默认 R48 使用 101 个寄存器。[R50 反汇编资源](runs/r50/resources.log) · [R48 反汇编资源](runs/r48/resources.log)

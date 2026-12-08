# Qwen4 CUDA GDN 循环状态精度筛选

三个种子的 Prefill 与 Decode 复验均已完成。[最终复验数据](gdn-bf16-verification.md)

C64 纯解码画像中，CUDA GDN decode/MTP 占累计内核耗时的 29.11%。模型配置指定 FP32 循环状态。固定镜像的 CUDA MTP 算子也支持 BF16 状态，提供一个可单独测量的缓存精度候选。每个槽位含 32×128×128 个状态元素，存储从 FP32 的 2 MiB 降为 BF16 的 1 MiB。实际时间收益与误差待测。 [C64 纯解码画像](mean-sla-moe-triton-decode-profile.md)

算子筛选沿用 64 条请求、每条 4 个投机解码 token 的形状。上游 QKV、门控和投机接受长度用固定合成输入，层 0、20、38 的 A_log、dt_bias 和归一化权重从同一模型快照只读加载。两侧维持一样的 CUDA 内核和输入，分别保存 FP32 和 BF16 循环状态。在 1、8、32、128、256 步比较输出及状态误差，再以 40 次交错 CUDA Graph replay 测量中位耗时。

离线预检核对了 CUDA 算子接口、三个层的权重形状和检查点声明精度。首次启动在计算校验和时多传了一个参数，退出发生在启动 GPU 容器之前。修正后使用原模型挂载路径复验五项校验和，并保留原失败日志。重试进 GPU 0 队列，日志 `runs/gdn-state-dtype-retry-job.log`，进程 1800755，记录目录为 `runs/gdn-state-dtype-20261208T005154Z-uUEguq`。若算子筛选出现候选，再用正式解码吞吐、长序列和原生精度对照评估服务影响。

算子测试已完成。三个实测层的 CUDA Graph replay 中位耗时均从 0.478848 ms 降至 0.245376 ms，降低 48.76%。第 256 步的输出相对 RMSE 为 1.99%–2.48%。[实测报告](gdn-state-dtype-result.md)

GPU 0 队列已加入服务级筛选，日志为 `runs/mean-sla-gdn-bf16-job.log`。沿用 Triton MoE 固定 MTP3 配方，仅切换 GDN 循环状态精度。用 seed 1013 配对测试 8192→1 的 C8 以及 8192→1024 的 C64、C66。若候选解码在 SLA 内出现吞吐提升，沿用同一份 GPQA 100 题检查精度。

Seed 1013 的 FP32 对照已完成。C8 的输入吞吐为 33,120.99 token/s，平均 TTFT 1,911.30 ms。C64 的输出吞吐为 2,068.54 token/s，平均 TPOT 29.09 ms。C66 的输出吞吐为 2,063.35 token/s，平均 TPOT 29.9895 ms，距 30 ms 门限仅约 0.0105 ms。C66 的逐请求 P95 TPOT 为 46.01 ms，660 条中 396 条的 TPOT 不超过 30 ms。三档共 1,380 条正式请求全部完成，前缀命中增量为零。C64 使用此前 3/3 达标的同一容器配置，另一次启动后仍达标。原始记录见 `runs/mean-sla-gdn-bf16-20261208T012903Z-bEvUho/control/points/`。

BF16 候选已完成初始化和 API、聊天、推理、工具调用、图像冒烟。容器参数校验确认只改变 GDN 循环状态缓存精度，启动日志记录了 `mamba_ssm_cache_dtype=bfloat16`。Seed 1013 的 C8 Prefill 配对中，BF16 输入吞吐为 32,990.60 token/s，比 FP32 低 0.39%。平均 TTFT 为 1,920.06 ms，比 FP32 增加 8.77 ms。两侧各 80 条请求逐条通过长度校验，前缀命中增量为零，均达到 2,000 ms 门限。BF16 原始记录 `candidate/points/o1-c8.json` 的 SHA256 为 `fdffa2be51135c21e8ed9974be3975ef3d77e2f5d1f324d1b3e97e2693ac8b7b`。

同一 seed 的 C64 Decode 配对中，输出吞吐由 2,068.54 升至 2,190.28 token/s（+5.89%），平均 TPOT 由 29.09 降至 27.29 ms，P95 TPOT 由 44.23 降至 41.13 ms。平均 TTFT 从 1,386.41 增至 1,428.41 ms，首批平均 TTFT 从 9,045.03 增至 9,135.13 ms。

C66 Decode 的输出吞吐由 2,063.35 升至 2,213.96 token/s（+7.30%），平均 TPOT 由 29.9895 降至 27.88 ms，P95 TPOT 由 46.01 降至 43.20 ms。平均 TTFT 从 1,437.33 降至 1,428.96 ms，首批平均 TTFT 从 9,333.30 增至 9,409.68 ms。三档共 2,760 条正式请求逐条通过实际长度校验，前缀命中增量为零。性能是单种子配对筛选。[完整三档结果](gdn-bf16-service-screen.json) SHA256 `8fceb15e3e5fce13a6e6d81bbdedfd1c8969221cfb4cfac4715e6739e5f6e358`。

## GPQA Diamond 100 题

两侧的 100 条样本序号、提示和打乱后的答案标签逐项一致。FP32 为 82/100，BF16 为 83/100。78 题两侧都对，4 题仅 FP32 对，5 题仅 BF16 对，13 题两侧都错。90 题提取答案一致。双侧精确 McNemar 检验 p=1.00；这 100 题的精度差和等价性仍需更多证据。

FP32 和 BF16 分别有 8 题和 9 题达到生成上限且无可提取答案。输出 token 总数为 628,638 和 641,742。服务级性能和精度保留各自的测试口径。BF16 当前保留为候选，待长上下文和独立吞吐复验。[GPQA 配对结果](gdn-bf16-gpqa-comparison.json) SHA256 `e00bc6569e49bf8cf5c081de2c30429e1e43a829f436184c23920fa4c3947fa7`。

## 长上下文配对诊断

如果 BF16 服务筛选值得复验，在相同 GPU 和配方下分别对 FP32、BF16 运行 [长上下文召回脚本](../quality/long-context-recall.py)。每侧 27 条，固定实际输入 8,192、32,768、65,536 token。每档把八位验证码放在 10%、50%、90% 的位置，各跑 3 个固定 seed。用温度 0 的补全接口检查验证码是否完全匹配。保存逐条回答、服务端 token 数校验及 prompt token SHA256，并按长度报告两侧正确数和成对回归、恢复数。

服务依次启动并由同一 GPU 0 锁保护。两侧分别调用 `python3 quality/long-context-recall.py evaluate <新 JSONL 路径>`，再用 `python3 quality/long-context-recall.py compare <FP32 JSONL> <BF16 JSONL>` 汇总。使用模拟端点验证了 27 个固定长度案例、3 个植入的答案回归以及提示词哈希不一致时的拒绝行为。真机诊断待服务筛选结果。该测试覆盖重复文本下的精确召回，GPQA 仍使用独立的 100 题样本。

[运行脚本](../configs/verify-gdn-bf16-long-context.sh) 已通过 Bash 语法、历史容器身份和条件检查，进程 1875297 使用同一把 GPU 0 锁排队。只有当前服务筛选报告落盘、至少一档 BF16 解码在原门限内提高吞吐，且 GPQA 配对文件已生成，才会启动两侧正式诊断。日志为 `runs/gdn-bf16-long-context-job.log`。

FP32 的 27 条请求已完成，服务端实际 token 数均正确。原规则要求整段补全仅含验证码，结果为 0/27。27 条都达到生成长度上限；其中 26 条以正确八位数字开头，之后继续生成重复答案、解释或文档文本。保留严格分数，并用 `compare --leading-code` 对两侧同一组原始回答补做首段数字复算。该规则只接受回答开头独立的八位数字，提示词哈希或正确答案不一致时拒绝配对。首段数字复算是观察输出后新增的诊断口径。

| 实际输入 | 严格整段匹配，FP32 → BF16 | 首段数字诊断，FP32 → BF16 |
| ---: | ---: | ---: |
| 8,192 | 0/9 → 0/9 | 8/9 → 9/9 |
| 32,768 | 0/9 → 0/9 | 9/9 → 9/9 |
| 65,536 | 0/9 → 3/9 | 9/9 → 9/9 |

27 对提示词 token 哈希与预期答案逐一匹配，实际输入长度均通过验证。首段数字诊断无 BF16 回退，8K 有一条由错转对。原严格规则主要读到了对输出格式的遵循情况。原始逐条输出保存在 `runs/gdn-bf16-long-context-20261208T021904Z-xPqmmw/`。 [严格汇总](gdn-bf16-long-context-strict.json) · [首段数字汇总](gdn-bf16-long-context-leading-code.json)

逐条输出 SHA256：FP32 `b6454696767e8b3ebed954550454b5afe83064e608735d45f418b19cf4b5519e`，BF16 `a8222f0ac8e6d0a662c6094e1695753c8651013c1efdb091e3ace150b07fa22b`。

## 独立吞吐复验准备

已为 [配对运行脚本](../configs/verify-mean-sla-pair.sh) 增加 GDN BF16 模式。C64 与 C66 使用三个新种子 1014、1015、1016，每档仍为 8,192→1,024、N=10C、平均 TPOT ≤30 ms。每侧分别重启。第二对先测 BF16 并反转两个并发点的顺序。每对完成后复算实际长度、吞吐、缓存增量和达标情况，并保存配对吞吐比的几何平均和范围。

离线复用筛选的原始 C64/C66 数据，重算出 +5.89% 和 +7.30%，并验证缺失种子时完整汇总会拒绝。GPQA 与长上下文诊断完成后已启动三种子复验，进程 1904635，日志 `runs/mean-sla-gdn-bf16-verification-job.log`，证据目录 `runs/mean-sla-gdn-bf16-verification-20261208T025816Z-QAqzjI`。运行前复核了容器身份，八项运行器、比较脚本和先前质量记录的校验和均匹配。第一对先运行 FP32，候选完成同样的两档请求后才形成配对结果。

每对落盘后，用 `python3 benchmarks/summarize-mean-sla-request-latency.py --verification-root <复验目录>` 复算全程、首批和后续请求的 TTFT 与 TPOT 分布，并核对成对汇总与原始请求中的均值、吞吐和请求数。已用原始筛选数据复算 C64 P95 TPOT 44.23→41.13 ms、C66 46.01→43.20 ms，并验证篡改汇总中的延迟均值会被拒绝。该报告继续沿用原平均 TPOT 门限，同时保留 P95 和首批延迟作为诊断。

Seed 1014 的 FP32 C64 完成 640/640 条正式请求，前缀命中增量为零。输出吞吐 2,081.60 token/s，平均 TPOT 28.72 ms，P95 TPOT 44.42 ms；首批和后续平均 TTFT 分别是 9,037.91 ms 和 572.87 ms。该点仅为第一对的对照测点。原始结果 `seed-1014/control/points/o1024-c64.json` 的 SHA256 为 `133af2c6a4d76b4fd87b43918d8c88fddc957cbaacca48820c640f8363c54168`。

同一 FP32 服务的 C66 完成 660/660 条正式请求，前缀命中增量为零。输出吞吐 2,057.89 token/s，平均 TPOT 30.13 ms，超过 30 ms 门限，P95 TPOT 为 46.13 ms。原始结果 `seed-1014/control/points/o1024-c66.json` 的 SHA256 为 `5fbf12022f2887ff04572d793844bd5fc67e984a68384498362b5a9d90085ee8`。FP32 测点已齐，GPU 0 已切换到 BF16 候选。

Seed 1014 两侧暖机后的启动日志记录，GPU KV cache 规划容量由 FP32 的 6,303,578 token 增至 BF16 的 6,513,780 token（+3.33%）。两侧暖机后的 KV 缓存显存预算分别为 42.27 GiB 和 42.25 GiB，单请求上下文上限均为 1,048,576 token。此值反映引擎内存规划，实际可承载并发仍以负载实测为准。[规划数据及日志指纹](gdn-bf16-seed1014-kv-capacity.json)

Seed 1014 的 C64 已形成独立配对。BF16 输出吞吐 2,227.25 token/s，比 FP32 的 2,081.60 高 7.00%。平均 TPOT 由 28.72 降至 26.75 ms，P95 由 44.42 降至 41.05 ms，首批平均 TTFT 由 9,037.91 增至 9,045.28 ms。两侧共 1,280 条正式请求均通过长度校验，前缀命中增量为零。候选原始记录 `seed-1014/candidate/points/o1024-c64.json` 的 SHA256 为 `5512b55d449c0813b12bd6f7e24d52106a50aa08b682d18fbdaccfa570887c40`。

Seed 1014 的 C66 也完成配对。BF16 输出吞吐由 2,057.89 提至 2,209.00 token/s（+7.34%），平均 TPOT 由 30.13 降至 27.94 ms，P95 由 46.13 降至 42.48 ms。C64 与 C66 两侧共 2,600 条请求均通过实际长度校验，前缀命中增量为零。[首组完整配对及尾延迟](gdn-bf16-verification-seed1014.json)

## 同种子 Prefill 复验

此前 seed 1013 的服务筛选覆盖 Prefill 和 Decode。三种子复验的既有运行器仅覆盖 Decode，因此在同一 GPU 0 队列补上 [Prefill 配对](../configs/verify-gdn-bf16-prefill.sh)。使用同一 FP32 和 BF16 容器、种子 1014、1015、1016，固定实际输入 8,192、输出 1 token、C8，每侧每种子 80 条正式请求，平均 TTFT 门限 2,000 ms。与 Decode 复验相同，第二种子先测 BF16。运行器在独立重启后暖机，并逐点检查实际长度、缓存增量与门限。

Prefill 进程 1923808 等待现有 Decode 三组完成，再使用同一把 GPU 0 锁。两个负载使用匹配的种子和配方，分时测量。已用原始筛选 C8 数据离线复算，并确认 Decode 配对不完整时会拒绝启动。待 Prefill 实测完成后，按组把新点和轮次记录一并更新。日志 `runs/gdn-bf16-prefill-verification-job.log`。

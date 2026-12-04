# 原生 vLLM 1P1D 优化复测

使用 003、004 共 16 张 NVIDIA L20D。每轮独立重建 P、D、代理并完成冒烟，使用 AgentX 1.0.14 的同一份 393 条轨迹语料，并发 20、种子 42、正式计时 1200 秒。P 侧保留本地前缀缓存，D 侧只使用 NIXL 交接与请求自身的 KV。SLA 同时要求 TTFT ≤ 2 秒、TPOT ≤ 70 ms，整体通过率门槛为 95%。

| 配置 | 输出（tok/s） | SLA goodput（tok/s） | TTFT P95（ms） | TPOT P95（ms） | ITL P95（ms） | 成功/总数 | SLA 通过率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线，DSpark 4 | 293.82 | 166.43 | 10211.14 | 85.30 | 85.30 | 527/527 | 59.58% |
| DSpark 2 | 805.94 | 697.98 | 3943.30 | 10.03 | 10.03 | 1148/1150 | 91.30% |
| DSpark 2，P 自适应分块上限 | 806.85 | 704.51 | 5519.04 | 10.09 | 10.09 | 1136/1138 | 89.63% |

## DSpark 4 → 2

两端只调整草稿数，D 配套的 CUDA Graph 最大捕获大小保持 60 token。正式窗口内，输出吞吐从 293.82 增至 805.94 tokens/s（单次观测增加 174.30%）。TTFT P95 降低 61.38%，TPOT 和 ITL P95 降低 88.24%，SLA 通过率增加 31.72 个百分点，仍低于 95%。两条错误均为 AgentX 的 `InvalidInferenceResultError`，错误率 0.17%。

D 的草稿接受比例从 43.30% 升至 58.57%，运行请求的采样中位数从 18.5 降到 8。D 平均 GPU 利用率仍有 97.07%，NIXL 的逐次传输平均耗时从 90.43 ms 降到 17.42 ms，传输失败和 KV 过期计数为 0。不同长度和不同数量的请求在每轮固定窗口中得以完成，这些数值用于解释可观察的服务表现。 [DSpark 4 汇总](../runs/rsi20261203-c20/e03-seed42-nod-prefix/summary.json) · [DSpark 2 汇总](../runs/rsi20261203-c20/e03-dspark2-seed42/summary.json)

1,148 个成功请求中，97 个 TTFT 超过 2 秒。具备 TPOT 的 1,147 个请求均低于 70 ms。TTFT 超门槛的请求中有 70 个落在 32,769–131,072 token 区间，该区间有 828 个成功样本。P 的等待队列采样中位数为 0，峰值为 15，D 的峰值为 1。 [按输入长度拆分的 TTFT](../runs/rsi20261203-c20/e03-dspark2-seed42/length-breakdown.json) · [P 端采样](../runs/rsi20261203-c20/e03-dspark2-seed42/node003/e03-dspark2-telemetry.json) · [D 端采样](../runs/rsi20261203-c20/e03-dspark2-seed42/node004/e03-dspark2-telemetry.json)

## Prefill 自适应分块上限

第二轮沿用 DSpark 2，P 保持长输入阈值 4096 与每批 token 上限 16384，启用 `--long-prefill-token-threshold-adaptive`。在两到三个请求可调度时，该选项让长输入使用其可分配的预算。

相对固定分块，输出吞吐增加 0.11%，SLA goodput 增加 0.94%。TTFT P95 从 3.94 秒升至 5.52 秒，SLA 通过率降低 1.67 个百分点。具备 TPOT 的 1,135 个请求全部低于 70 ms，115 个成功请求的 TTFT 超过 2 秒。32,769–131,072 token 区间的 TTFT P95 从 3.29 秒升到 5.62 秒。P 等待数的采样均值由 0.58 升至 0.74，峰值由 15 升至 16。D 端平均 GPU 利用率为 97.44%，NIXL 传输失败和 KV 过期计数为 0。 [AgentX 汇总](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/summary.json) · [输入长度分布](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/length-breakdown.json) · [P 端采样](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/node003/e03-adaptive-telemetry.json) · [D 端采样](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/node004/e03-adaptive-telemetry.json)

## 筛选判定

1P1D 优先保留固定分块的 DSpark 2。它的原始吞吐超过双 TP8 的 750.08 tokens/s，双 TP8 的首 token P95、SLA goodput 和 SLA 通过率仍占优。两轮优化均低于 95% 请求通过率，已登记为未晋级。结果为单种子 42 筛选，未进入多种子配对确认。 [第一轮记录](../observability/iterations/rsi20261203-e03-dspark2-screen.json) · [第二轮记录](../observability/iterations/rsi20261203-e03-adaptive-screen.json) · [双 TP8 对照](topology-comparison.md)

## 单请求长上下文与中断复查

第二轮正式计时结束后，1P1D 成功处理了 **1,046,117 个输入 token**、生成 98 个 token 并返回约定标记，整请求用时 46.56 秒。该次探针单独运行，正式 C20 的最长成功输入为 686,721 token。 [近 1M 探针](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/e03-adaptive-near-1m.json)

流式断开时，D 有一个运行请求和非零 KV 占用。在断开后的 2.02 秒内观测到运行、等待和 KV 占用均归零，后续探针返回正确答案。后续探针未观察到独立的 `reasoning_content` 字段。 [流式断开记录](../runs/rsi20261203-c20/e03-dspark2-adaptive-seed42/e03-adaptive-cancel-reasoning.json)

## 复跑配置

使用同一份 [原生 vLLM 启动脚本](../benchmarks/launch-native-1p1d.sh)，003 启动 `prefill` 和 `proxy`，004 启动 `decode`。先按 [三组实验协议](../benchmarks/experiment-protocol.md) 验收 RDMA、装载同版本镜像和模型、配置两端共用环境。现场设置 `UCX_TLS=rc,cuda_copy,cuda_ipc,self` 和 `UCX_IB_GID_INDEX=3`。各轮的角色覆盖项如下。

| 环境变量 | 角色 | DSpark 4 | DSpark 2 | DSpark 2，P 自适应 |
| --- | --- | ---: | ---: | ---: |
| `DSPARK_NUM_TOKENS` | P、D | 4 | 2 | 2 |
| `LONG_PREFILL_THRESHOLD` | P | 4096 | 4096 | 4096 |
| `LONG_PREFILL_ADAPTIVE` | P | 0 | 0 | 1 |
| `DECODE_GRAPH_MAX_TOKENS` | D | 60 | 60 | 60 |

切换草稿数时重新启动两端，草稿数在 P、D 上保持相同。D 的 CUDA Graph 捕获形状随每序列验证步长变化，DSpark 4 为 20、40、60，DSpark 2 为 12、24、36、48、60。

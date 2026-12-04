# 两节点 AgentX C20 拓扑对比

003、004 各 8 张 NVIDIA L20D，三种拓扑均使用同一主模型与 tokenizer、AgentX 1.0.14、393 条公开轨迹、总并发 20、种子 42、计时 1200 秒和 1,048,576 token 的配置上限。表中延迟是逐请求 P95，ITL 是 AIPerf 导出的每请求平均 token 间隔的 P95。输出吞吐取 AgentX 汇总，SLA goodput 用符合 TTFT ≤ 2 秒和 TPOT ≤ 70 ms 的请求输出量除以包含排空的时长。

| 拓扑 | 输出吞吐（tok/s） | SLA goodput（tok/s） | TTFT P95（ms） | TPOT P95（ms） | ITL P95（ms） | 成功/总数 | SLA 通过率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 双 TP8，两个独立实例 | 750.08 | 708.31 | 1376.46 | 15.84 | 15.84 | 966/967 | 97.31% |
| 两机一个实例（TP8×PP2） | 671.19 | 631.40 | 1715.04 | 19.57 | 19.57 | 879/881 | 95.12% |
| 原生 vLLM 1P1D | 293.82 | 166.43 | 10211.14 | 85.30 | 85.30 | 527/527 | 59.58% |

本次两节点 AgentX C20，双 TP8 的吞吐、SLA goodput 和三项 P95 延迟均领先。TP8×PP2 次之，两种方案达到 95% 的 SLA 通过率门槛。1P1D 完成了全窗且无请求错误，SLA 通过率为 59.58%。这三项是各自落地配方的结果，包含引擎、缓存路由和调度参数差异。固定种子重播相同语料，闭环回放在固定时间内完成的请求数随服务速度而变化。

按表格顺序，三组成功请求的最长输入为 686,716、686,722 和 669,891 token。1,048,576 token 是服务配置上限，表中的压力来自 AgentX 实际回放的输入分布。

在这三组基线之后，原生 1P1D 的 DSpark 草稿数和 P 侧分块策略分别用同一 AgentX C20 协议复测。 [1P1D 调优结果](optimization-results.md)

## 双 TP8、跨机单实例与固定分块 1P1D

以下 1P1D 采用 DSpark 2 和固定分块，其余两列沿用原拓扑实测。延迟为 Mean / P90。各轮采用相同并发、种子和计时窗口。输入吞吐按完整 prompt 计数。

| 指标 | 双 TP8 | TP8×PP2 | 1P1D，DSpark 2 固定分块 |
| --- | ---: | ---: | ---: |
| 输入吞吐（tok/s） | 82,980.28 | 78,566.85 | 94,844.42 |
| 输出吞吐（tok/s） | 750.08 | 671.19 | 805.94 |
| TTFT（ms） | 549.82 / 924.55 | 679.39 / 1,195.39 | 1,658.96 / 1,581.86 |
| TPOT（ms/token） | 10.06 / 14.55 | 11.90 / 16.35 | 6.87 / 9.55 |
| ITL（ms） | 10.06 / 14.55 | 11.90 / 16.35 | 6.87 / 9.55 |
| QPS（req/s） | 0.785 | 0.715 | 0.933 |
| E2E latency（s） | 6.41 / 13.91 | 6.77 / 14.28 | 5.31 / 11.12 |
| 实际 prompt 缓存命中率（按 token 汇总） | 94.62%，API 回包 | 94.72%，引擎本地 | 90.42%，P 本地 |
| D 侧远程 KV 命中率 | — | — | 99.999%，NIXL |
| 理论前缀可复用率（AgentX） | 96.08% | 95.91% | 96.09% |

双 TP8 的 API 回包含缓存 token 数。TP8×PP2 与 1P1D 使用原生 vLLM，两组启动未加 `--enable-prompt-tokens-details`，AgentX 的请求记录没有逐请求缓存命中数。服务端命中率用正式窗口边界之前的最近 Prometheus 快照做差，日志中的近段命中率用于交叉检查。D 关闭本地前缀缓存，99.999% 来自当次 P→D KV 交接，不计入 P 的跨请求本地缓存命中率。 [缓存计数器与日志摘录](../runs/rsi20261203-c20/cache-hit-comparison.json)

## 双 TP8

两台各保留一个 KSEO Dynamo/vLLM 实例、本地 Mooncake 池与独立前端。统一入口按会话哈希分流。正式请求时间跨度内，网关记录到 003 返回 433 个 HTTP 200 响应头，004 返回 535 个。这个计数在流式响应头送达时产生。AgentX 汇总中有 1 条 `InvalidInferenceResultError`。GPU 利用率以 15 秒间隔采样，003 平均 91.73%，004 平均 97.75%，两台的中位数均为 100%。

为适配现场镜像，配置将 Mamba 缓存设为 `align`，移除了 Uvicorn 参数与不适用草稿模型的固定注意力后端。DSpark 保留四个草稿 token。两台及统一入口均通过流式响应、结构化工具调用与 87,484 token 提示冒烟。正式回放中成功请求的输入长度中位数为 86,292 token，最大为 686,716 token。AgentX 退出码为 0。输出管道的 `tee` 退出码为 141，两个原始导出均完整可解析并已保存。

[AgentX 汇总](../runs/rsi20261203-c20/e01-seed42/summary.json) · [输入长度分布](../runs/rsi20261203-c20/e01-seed42/length-breakdown.json) · [GPU 与网关分流采样](../runs/rsi20261203-c20/e01-seed42/telemetry-summary.json) · [实验协议](../benchmarks/experiment-protocol.md)

## 两机单实例

第一次启动建成了 16 rank 的 NCCL 进程组，随后 vLLM 在 MNNVL 缓冲区的 PyTorch symmetric-memory rendezvous 等待。禁用自定义 all-reduce 后，模型初始化在默认启用的 Kimi 融合 GEMM all-reduce 中出现同类等待。TP16 配置禁用了这些需要单个 NVLink 域的优化，跨机链路仍由 NCCL 与 GPUDirect RDMA 提供。

TP16 后续在该运行时的 Kimi latent-MoE tail fusion 初始化中报出 `Failed to send fd: No such file or directory`，两端退出。两机单实例对照使用 TP8×PP2，TP16 没有产生性能分数。

TP8×PP2 在显存利用率上限 0.97 时通过了短请求、流式与工具调用。长输入冒烟在 PP1 出现 CUDA OOM，错误显示剩余 1.64 GiB 时需申请 2.89 GiB。降至 0.90 后通过完整冒烟，主模型上下文配置仍为 1,048,576 token，并保留 DSpark 4。

TP8×PP2 的输出吞吐比双 TP8 低 10.52%，TTFT P95 增加约 339 ms，TPOT P95 增加约 3.73 ms。两个 pipeline stage 的 GPU 利用率中位数都是 100%，PP0 平均 99.45%，PP1 平均 93.23%。 [AgentX 汇总](../runs/rsi20261203-c20/e02-seed42/summary.json) · [GPU 采样汇总](../runs/rsi20261203-c20/e02-seed42/telemetry-summary.json)

## 原生 vLLM 1P1D

以 InferenceX Dynamo 4P5D 参数为参照，缩为 003 上的一个 TP8 Prefill 和 004 上的一个 TP8 Decode。现场镜像的 `AttentionConfig` 不接受该配方的 `indexer_logits_dtype` 字段，实验使用该版本默认 logits dtype，保留 `indexer_kv_dtype=mxfp4`。

| 参数 | Prefill（003） | Decode（004） |
| --- | --- | --- |
| 并行 | TP8、DCP8、EP8 | TP8、DCP8 |
| 上下文上限 | 1,048,576 token | 1,048,576 token |
| KV / SSM | FP8 KV、MXFP4 indexer KV、FP32 SSM | 同左 |
| 调度序列上限 | 32 | 128 |
| 显存利用率参数 | 0.97 | 0.96 |
| 计算路径 | eager，`deep_gemm_mega_moe`、`deep_select`，长 Prefill 阈值 4096 | `latency_specialized`、ReplaySSM，CUDA Graph 20 / 40 / 60 |
| 投机解码 | DSpark，4 个草稿 token，block 验证 | 同左 |
| 本地前缀缓存 | 开启 | 关闭 |
| KV 交接 | NIXL / UCX producer | NIXL / UCX consumer |
| 专用端口 | API 28181，代理 28180 | API 28182 |

D 侧按照现场可用显存从 0.98 调整到 0.96。宽批量专用 MoE 图需要 152 个可同时驻留的 CTA，而设备报告 148 个 SM。D 的 CUDA Graph 预捕获上限改为 60 个 token，保留 128 个调度序列和 1M 上下文配置。 [1P1D 启动脚本](../benchmarks/launch-native-1p1d.sh)

流式响应、结构化工具调用和 87,485 token 的长输入均通过。D 端在整个冒烟期间记录 40 次 NIXL 传输、共 5,310,627,840 字节，传输失败、通知失败及 KV 过期计数均为 0。UCX 使用已验收的 `mlx5_bond_0:1` 至 `mlx5_bond_7:1`，RoCE v2 GID 3。 [冒烟结果](../runs/rsi20261203-c20/e03-seed42/e03-seed42-smoke.json) · [传输指标](../runs/rsi20261203-c20/e03-seed42/e03-seed42-nixl-after.prom)

首次正式回放启用了 D 本地前缀缓存。D 在合并本地部分块命中与远端块时触发 `truncate_computed_blocks` 的断言，AgentX 在故障率达到 32/313 时终止该轮。重跑关闭 D 的本地前缀缓存，两端重新启动及执行完整预热，保留 P 缓存和远端 KV 交接。首次回放保留为故障证据。 [中止的 AgentX 导出](../runs/rsi20261203-c20/e03-seed42/profile_export_aiperf.json)

正式无错误回放中，P 平均 GPU 利用率 14.97%，D 为 92.02%。D 端 DSpark 草稿接受比例为 43.30%，NIXL 计数记录约 1.236 TB 的交接数据，传输失败和 KV 过期均为 0。 [AgentX 汇总](../runs/rsi20261203-c20/e03-seed42-nod-prefix/summary.json) · [P 端采样](../runs/rsi20261203-c20/e03-seed42-nod-prefix/node003/e03-stable-telemetry.json) · [D 端采样](../runs/rsi20261203-c20/e03-seed42-nod-prefix/node004/e03-stable-telemetry.json)

## 跨模型参考

- 单机能容纳权重和目标 KV 缓存时，双副本是两节点扩吞吐的起点。vLLM 支持将不同节点上的副本交给外部入口分流。一个实例必须跨节点时，官方给出的常用 2×8 卡配法是 TP8×PP2。跨节点 TP16 也可部署，效果更依赖跨机互联。 [vLLM 数据并行](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/) · [vLLM 并行与扩展](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
- DistServe 在论文设定内联合调整 P/D 容量、并行度与放置。在超过 90% 请求满足延迟约束的条件下，论文报告最高 7.4 倍的达标请求率。原生 vLLM 的文档强调 P/D 拆分可以分别调 TTFT 和 ITL，并控制 ITL 尾部。固定两机、固定 1P1D 时，需把 KV 传输和两端排队都计入。 [DistServe（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [vLLM P/D 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)
- 合并部署也可通过分块 prefill 抑制长输入对正在解码的请求的影响。Sarathi-Serve 在论文的尾延迟约束下，报告 Mistral-7B 单 A100 上 2.6 倍、Yi-34B 双 A100 上最高 3.7 倍的服务容量。 [Sarathi-Serve（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)

## 机器归还

2026-12-04 03:21（北京时间）停止实验服务和采样。003、004 两台的租约容器数均为 0，16 张 GPU 显存均为 0 MiB，未观察到计算进程。两台的实验 API 和 NIXL 端口已停止监听。 [003 归还记录](../runs/rsi20261203-c20/final-release/node003/final-release.log) · [004 归还记录](../runs/rsi20261203-c20/final-release/node004/final-release.log)

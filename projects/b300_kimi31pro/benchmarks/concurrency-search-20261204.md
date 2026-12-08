# AgentX 并发拐点实验

窗口按北京时间 2026-12-04 22:00 至 2026-12-05 07:00 执行。22:00 后确认实际释放节点、线上入口状态及全部实验 GPU 空闲。每套部署使用同两台、16 张 GPU。实验入口 28180、worker 28181/28182、NIXL 28202。新租约在两端设 06:55 清理定时器，预留至 07:00 核验显存。

| 配方 | 初始参数与可比条件 |
| --- | --- |
| 双 TP8 | 每台一个独立 KSEO Dynamo/vLLM 实例和本地 Mooncake CPU 池，按会话分流，DSpark 4 |
| 原生 vLLM 1P1D | 参考 Dynamo 4P5D 逐角色配方。同两台各 TP8/DCP8，DSpark 2、P 固定分块 4096、D 关闭本地前缀缓存、NIXL/UCX |

固定 AgentX 1.0.14、语料 revision `23f152f6f0f9399a85901b89a6458def0ef16729`、同模型和 tokenizer、种子 42 和 1,048,576 token 配置上限。每点先由 AgentX 预热再进入正式窗口。每组按相同顺序构建缓存。保留每点的原始逐请求记录、窗口、失败、超时及上下文跳过。

两组实验代理都设 `PROXY_MAX_CONNECTIONS=1024`，避免用旧 C20 的 64 和 100 连接额度限制新搜索。记录代理连接错误和 1P1D 的 P/D 各自队列。若 AgentX 的实际在途请求无法达到期望负载，先查客户端或代理再解释引擎容量。

双 TP8 先核实两台的可用 CPU RAM。原配方每台为 2,048 GiB 池、8 GiB worker 缓冲和 768 GiB 预留。如果生产 provider 仍在运行，保持其服务，在两台采用同样的可容纳实验池并记录容量差异。用 `prepare-concurrency-replica.sh` 对两端分别生成并校验 Compose。脚本只使用本地固定镜像和带新租约标签的实验 Compose，通过后再启动。

## 判定和曲线

均值按正式窗口中有对应数据的成功请求计算。Mean TTFT ≤ 10,000 ms 且 Mean TPOT ≤ 50 ms 方可通过。TPOT 是从首 token 到输出完成的时间除以输出间隔数。无效或中止的回放记录原因并复查，不能充当超过延迟门槛的证据。逐请求通过率仍可作为说明，继续用两个均值判定本轮门槛。

AgentX 的逐请求导出可能省略收尾超时后取消的请求。另保留 profiling 日志的完成数、取消数和缺少逐请求记录的数量。完整阶段日志与导出都已取得时，两份计数分别呈现。

初始探针 C64，正式窗口使用 AgentX 1.0.14 要求的最低有效时长 900 秒。首次传入 300 秒在参数校验阶段被拒绝，未发放负载；保留原日志。通过侧按倍数扩展，失败侧减半，拿到上下界后再二分。先验证高并发下压测客户端自身未成为瓶颈。用 `--point` 补测低并发、外侧和拐点邻域。临界点用 1200 秒复查通过侧及相邻失败侧，记录反转和近门槛噪声。出现反转时扩扫周围点并用种子 43 确认。未覆盖失败侧时将最高通过值明确记为已测下界。

横轴使用 InferenceX AgentX 的 `e2e_normalized_interactivity_p90`。它以每条请求的端到端耗时除以输出 token 数，取每 token 耗时的 P90 再求倒数，单位为 tok/s/user。纵轴使用 `output_token_throughput.avg / 16`。按并发升序连线并标注各点并发与 SLA 状态。绘制单独的基线、优化和未通过点。拐点以达标的实测 Pareto 曲线判定，与最大达标并发分别报告。单一 C20 点只作历史锚点。 [AIPerf 指标定义](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#e2e-normalized-interactivity)

## 运行入口

选择已分配节点中拥有经过验证离线缓存的一台作为固定客户端。缓存缺失时，在租约已生效的节点运行 `install-agentx-offline.sh PINNED_ARCHIVE FRESH_CLIENT_DIR MODEL_DIR`，校验原始归档和 wheel，并确认 393 条轨迹及同一份模型 tokenizer 都能离线读入。由 `start-concurrency-role.sh` 启动隔离角色。两端用同一实验密钥、租约新建的独立目录和定时器，双 TP8 交给它已校验的 Compose，1P1D 交给它已验收的 RoCE 接口。各角色就绪后先通过长输入、流式和工具调用冒烟，再开始采样和搜索。然后在客户端的固定 venv 中执行：

```bash
export EXPERIMENT_DEADLINE=2026-12-05T07:00:00+08:00
python benchmarks/search_agentx_concurrency.py http://PREFILL_OR_INGRESS_IP:28180 TOKENIZER_DIR NEW_OUTPUT
python benchmarks/search_agentx_concurrency.py http://PREFILL_OR_INGRESS_IP:28180 TOKENIZER_DIR CONFIRM_OUTPUT \
  --seconds 1200 --point PASS_CONCURRENCY --point NEIGHBOR_CONCURRENCY
python benchmarks/plot_agentx_concurrency.py TRADEOFF.png \
  --series "Dual TP8" DUAL_RUN/search-points.json \
  --series "Native 1P1D" PD_RUN/search-points.json
```

先完成两组基线。1P1D 后续每次独立筛选一个因素，围绕已观测的边界复测。优先根据当轮运行与等待队列、P 分块时延、D 批量及 CUDA Graph 覆盖、NIXL 耗时选择变量。首选可测试方向为 P 固定分块 4096→2048、以及 D 的 DSpark 草稿数与 Graph 覆盖。依据每轮真实结果选择下一变量，追加 Dashboard 轮次并持续迭代到用户停止或实验窗口到期。上一轮 C20 任务卡的候选数不作为此次停止条件。

## 临界点复核与续测

按 AgentX 的根关联 ID 分组，逐次去掉一个分组，再对有 TTFT 的成功请求重算均值。双 TP8 的 C111 留一范围为 9.497–10.165 秒，C112 为 9.901–10.300 秒，两档都跨过 10 秒门槛。原生 1P1D 的 C48 在 56 次留一重算中均超标，范围为 14.458–18.889 秒。留一范围用于描述本次观测对轨迹组成的敏感度。正式判定沿用完整窗口的原始请求均值。 [逐请求复核结果](../runs/rsi20261204-concurrency/ttft-sensitivity.json)

C40 的两轮正式回放有 773 个共同完成的轨迹轮次。按来源轨迹、轮次和子任务位置配对后，2048 分块的平均 TPOT 低 5.12%，平均 TTFT 低 0.37%。两组配对请求的输出 token 数逐条一致。全窗口的 Prefill 平均排队时间从 5.61 秒降到 4.56 秒，平均 Prefill 阶段耗时从 1.54 秒升到 2.85 秒。配对复核仅覆盖两轮共同完成的请求，并发背景负载随回放进度变化。 [C40 配对数据](../runs/rsi20261204-concurrency/c40-paired-turns.json)

明确下一轮机器窗口后，优先在同一 C44 上测原生 4096 分块和候选 2048 分块，两组保持 16,384 批量 token 预算、seed 42、900 秒正式窗口和每路 10 条压力预热请求。基线从 C40 通过、C48 失败的范围继续折半。候选从 C40 已通过出发，按同口径找进入失败区的相邻点，再对两组各自的边界复测。双 TP8 优先配对复测 C111/C112，尤其关注换种子后 10 秒附近的反转。

# 测试基准模块

在任务提示里写「用基准 2 测试，分别搜索 Prefill 和 Decode 的最大达标并发」即可指定协议。基准 1–4 对应 `B1@1`–`B4@1`，参数见 [profiles.json](profiles.json)。先完成目标硬件验收，再将选定基准、场景、压测命令和项目参数冻结到项目的 `benchmarks/`，并在任务卡填写 `workload.benchmark_profile` 和 `workload.matrix_ref`。一次任务可引用多个基准，每套独立记录。

基线与候选共用请求、tokenizer、模板、缓存策略、预热、采样、计时、错误规则和机器资源。记录实际输入输出长度、并发、成功、错误、超时和吞吐单位，预热不计入正式统计。协议变化须重新建立可比基线。四套基准定义压测方式，部署、质量评估和晋升仍使用项目任务卡。

## 基准 1 · 固定长度吞吐矩阵

| 输入 token | 输出 token | 客户端并发 |
| ---: | ---: | --- |
| 1024 | 1024 | 1、16、64、256 |
| 8192 | 1024 | 1、16、64、256 |

闭环限并发发请求，共八格。默认每格正式请求数为 10 × 并发，可在任务卡预先锁定其他样本量。两组都用服务端 tokenizer 核验实际输入和生成长度，固定提示生成种子、前缀复用策略和 EOS 处理。长度不符或无法达到目标负载时标记，并保留失败点。报告系统输出 tok/s、按实际服务 GPU 归一的 tok/s/GPU、请求/s、TTFT 和 TPOT 的均值及尾延迟。

## 基准 2 · SLA 并发搜索

| 场景 | 输入 / 输出 token | 每个并发点的正式请求数 | 延迟门槛 |
| --- | --- | --- | --- |
| Prefill | 8192 / 1 | 10 × 并发 | mean TTFT ≤ 2 s |
| Decode | 8192 / 1024 | 10 × 并发 | mean TPOT ≤ 30 ms |

延迟用逐请求样本的算术均值，与现有 DSV4.1 项目保持一致，同时报告 p95 和样本数。每条请求的 TTFT 从发出到首 token，包含排队。TPOT 按首 token 到最后 token 的耗时除以输出 token 数减一，输出仅一个 token 时留空。正式点按约定发足 10C 条，失败和超时单列并按任务预定错误门槛判定。计时或样本不完整的点标记为无效。

两场景各自冻结搜索上下界。从低并发向上扩展，取得达标和超标点后细搜，复测最高达标点与其相邻上界。未观察到边界时报告「至少达到已测上限」。观察到不单调时补测相邻区间，并报告最高**实测**达标点和最高达标吞吐点，两者可能不同。

## 基准 3 · Local Inference Lab DSV4.1

以 [DSV4.1 公开测量](https://docker.local-inference-lab.ai/bench/runs/5OATR2K5GsBY) 的 [原始运行 JSON](https://docker.local-inference-lab.ai/bench/runs/5OATR2K5GsBY.json) 为协议来源。该运行使用 lil-bench 1.4 包装 llm-inference-bench 0.7.9。下列命令按原始 `bench_command` 保留负载参数，主机和模型名按项目替换。[固定版本工具文档](https://github.com/local-inference-lab/llm-inference-bench/tree/dcdfe05b19e489c4ae27321131aafb6fc5028f50)

```bash
python llm_decode_bench.py --host http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash \
  --concurrency 1,8,16 --contexts 0,65536,131072 \
  --duration 30 --max-tokens 2048 \
  --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20 \
  --no-resume --no-calibration-cache --hw-monitor-interval 2 \
  --display-mode plain --output local-inference-lab.json
```

- **冷 Prefill** 为单请求测试，目标上下文 32768、131072，工具的每档 prefill 采样时长参数为 20 s。记录实发 prompt token、TTFT 和 prompt tok/s。
- **持续 Decode** 为 0、65536、131072 上下文与 C1、C8、C16 的九格，每格 30 s，单请求生成上限 2048。保留工具的上下文填充和预热流程，记录聚合及单流 tok/s、配置与实际并发，以及容量限制、未填满和跳过标记。

这里的上下文标签和生成上限与请求实际长度分开记录。外部运行和本仓库复测的权重、镜像、拓扑与缓存身份分别登记。参见 [DSV4.1 本地复测归档](../projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123/README.md#local-inference-lab-协议)。

## 基准 4 · Kimi-K3.1-Pro Dynamo 2P2D AgentX

以本地 [四机对比报告](../projects/b300_kimi31pro/reports/four-node-pd-comparison.md) 和 [原始并发搜索索引](../projects/b300_kimi31pro/runs/rsi20261205-four/dynamo-2p2d-c640/search-points.json) 为准。参考部署使用四机 32 GPU，2 Prefill + 2 Decode，文本回放，上下文配置上限 1,048,576。固定 AgentX 1.0.14、相同模型与 tokenizer、393 条公开多轮轨迹及 [语料 revision](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729)、种子 42。每点使用 AgentX 必需的 primer，并追加每 lane 10 条预热请求，再进入 900 秒正式窗口。请求数随回放和服务速度变化。

两个均值门槛同时满足才算延迟达标：TTFT ≤ 10 s、TPOT ≤ 50 ms。冻结缓存预热与跨点复用策略、代理连接额度和排空条件，保存实际在途并发、成功、错误、取消、上下文跳过以及排空未导出的请求。采用 [现有搜索器](../projects/b300_kimi31pro/benchmarks/search_agentx_concurrency.py)、[运行脚本](../projects/b300_kimi31pro/benchmarks/run-agentx-c20.sh) 与 [报告脚本](../projects/b300_kimi31pro/benchmarks/report_agentx.py)。搜索器传 `--gpus 32 --seconds 900 --seed 42 --warmup-requests-per-lane 10`，并显式设置 `--lower`、`--start` 和 `--upper`。

记录最高实测达标并发、最高达标 tok/s/GPU 和吞吐–交互曲线。横轴沿用 AgentX 的 `e2e_normalized_interactivity_p90`（tok/s/user），纵轴为输出 tok/s ÷ 实际服务 GPU 数。用相同的拐点判定规则比较候选，并记录拐点对采样密度的依赖。历史种子 42 的 C373 达标、C374 超标，C240 是报告中的选定拐点。其他硬件或变更缓存、投机验证方式后重新实测。

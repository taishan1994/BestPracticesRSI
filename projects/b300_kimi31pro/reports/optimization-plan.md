# 1P1D C20 优化计划

对照使用 E03 的原生 vLLM 1P1D，各端 TP8/DCP8，共 16 张 GPU。主模型、DSpark 文件、AgentX 语料和运行时在组内固定。先取得三个拓扑的 seed 42 对比结果，再根据 E03 的实测瓶颈选择首个候选。基线与候选采用新启的服务，保留相同的预热、会话路由、计时和缓存条件。

| 阶段 | 从同一时段提取的证据 | 第一轮候选及验证条件 |
| --- | --- | --- |
| Prefill | 排队、输入长度与 TTFT，P 端 GPU 利用率及批处理情况 | 若长输入使 P 排队持续升高，单独调整 P `MAX_BATCH_TOKENS`，同时核对短输入 TTFT 和长上下文冒烟。 |
| NIXL KV 交接 | P/D 的 KV 传输日志、失败数、耗时与字节数，检查 RDMA 路径 | 若交接耗时主导 TTFT，先按实际使用的 HCA 复核是否拥塞，再验证单一 UCX 设备映射变更。保留 RDMA 的正确性与失败证据。 |
| Decode | D 端调度队列、运行中请求、解码吞吐、DSpark 接受率，TPOT 与 ITL 分布 | 若低接受率伴随 TPOT/ITL 上升，单独比较 DSpark 4 与 2，P/D 配置同时切换。若调度排队已打到上限，优先对照 D `MAX_NUM_SEQS`。 |

P、D 使用同一模型、同一 tokenizer、同一种 FP8 KV 与 MXFP4 indexer KV、相同 TP/DCP 和 SSM dtype。记录 NIXL/UCX 版本、实际 HCA、逻辑 block 配置、源端保留与消费完成时机。每个基线或候选先通过长上下文、流式、用量统计及工具调用冒烟。对 KV 交接，要看到 P 返回可用交接信息，D 完成消费，失败计数不增加。测试期间按固定间隔保留两台 GPU、调度和 NIXL 指标。

每次筛选只改变一个因素，并保留 E03 回滚命令。候选通过筛选后，以 seed 42、43、44 交替运行基线和候选，判断同一 seed 的吞吐、TTFT、TPOT 和 ITL 差异。用项目任务卡的 SLA 及收益门禁判定。候选不达标或时限不足时，保留其配置和实测记录。每轮记录运行 ID、配置差异、质量和错误率门禁，并登记到 OptimizationRSI Dashboard。

方法依据见 [Prefill、Decode 成本账](../../../knowledge/methodologies/ascend-deepseek-deployment.md)、[PD 阶段容量和 KV 契约](../../../knowledge/methodologies/metax-heterogeneous-pd-serving.md)、[批处理与投机解码的 SLA 对照](../../../knowledge/methodologies/sglang-antgroup-h20-deepseek.md) 和 [按运行证据定位 SLA 问题](../../../knowledge/methodologies/daocloud-vllm-deepseek-v32-sla.md)。

## 第一轮执行

基线锁定为 `e03-seed42-nod-prefix`。它完成了整个回放窗口，527 个请求无错误，SLA 通过率为 59.58%。P 平均 GPU 利用率为 14.97%，D 为 92.02%。D 每次采样的运行请求中位数为 18.5，最高 24，草稿 token 总体接受率为 43.30%。同一窗口未观察到 NIXL 传输失败或过期。

第一轮在两端把 DSpark 草稿数从 4 降到 2。每组图捕获大小依所含的推测 token 数重新计算，最大捕获大小保持 60。D 在 12 个以上并发验证序列时，基线可能超过图捕获范围。减少草稿步长可让更大的序列批量进入已捕获形状，并减少低接受位置的验证成本。用同样语料、并发 20、种子 42 和 1200 秒窗口比较吞吐、P95 TTFT、TPOT、ITL、SLA goodput 和错误率。

## 第二轮执行

第一轮具备 TPOT 的请求全部满足 70 ms 门槛，97 个成功请求的 TTFT 超过 2 秒。D 等待峰值为 1，P 等待峰值为 15。第二轮保留 DSpark 2 和两端批量上限，只允许 P 的长请求分块阈值随当前可调度请求的 token 预算增大。使用同一测试窗口复查 P 等待、首 token 长尾与两端利用率。 [逐轮测量](optimization-results.md)

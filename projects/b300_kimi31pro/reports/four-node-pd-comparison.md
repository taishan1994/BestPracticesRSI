# 四机 TP8 副本与 Dynamo 2P2D

实验窗口为北京时间 2026-12-05 22:00 至 2026-12-07 07:00。003、002、004、005 各 8 张 NVIDIA L20D，设备报告每卡 275,040 MiB。相同 AgentX 1.0.14、模型、语料版本和种子 42，每个正式窗口 900 秒。通过条件为平均 TTFT ≤ 10 秒且平均 TPOT ≤ 50 毫秒。输出吞吐除以 32 得到 tok/s/GPU，交互速度使用 AgentX 的 `e2e_normalized_interactivity_p90`。

## 四机方案对比

| 部署 | 最高实测达标并发 | 最高达标输出 | 吞吐与交互拐点 |
| --- | ---: | ---: | --- |
| Dynamo 2P2D | C373 | C373，234.94 tok/s/GPU | C240，210.99 tok/s/GPU，平均 TTFT 2.17 s |
| 四个独立 TP8 | C237 | C236，131.90 tok/s/GPU | C128，113.07 tok/s/GPU |

在种子 42 的实测中，Dynamo 2P2D 的最高达标并发和每卡最高达标输出分别高 **57.4%** 和 **78.1%**。2P2D 使用 InferenceX 官方合成接受和 `--language-model-only`。四台独立 TP8 的实际启动配置使用实际验证和 `--enable-multimodal`。两组 AgentX 均回放文本，结果反映各自整套配方的文本推理表现。2P2D 的相邻边界为 C373 达标、C374 超标。 [两方案吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png) · [Dynamo 搜索索引](../runs/rsi20261205-four/dynamo-2p2d-c640/search-points.json) · [四副本搜索索引](../runs/rsi20261205-four/four-tp8/search-points.json) · [部署手册](dynamo-2p2d-deployment.md)

## Dynamo 2P2D 正式配方

12 月 6 日按用户要求停止原生 vLLM 补测，C20 未完成正式窗口，C64 未发放请求。四台原生容器已停止，32 张 GPU 均实测为 0 MiB。已完成的原生数据保留为历史对照。

Dynamo 2P2D 从 InferenceX 已完成 C640 测量的提交 `747bde06049a6ed0e59c5708721c18adb747dfc1` 渲染。角色和部署差异如下。 [原始配方](../runs/rsi20261205-four/dynamo-2p2d/dynamo-747bde-reference.yaml) · [实际渲染配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-c640.json) · [InferenceX PR](https://github.com/SemiAnalysisAI/InferenceX/pull/5175)

| 项目 | Dynamo 2P2D 设定 |
| --- | --- |
| 节点 | P 为 003、002，D 为 004、005，每 worker 一台 8 卡节点 |
| 运行时 | 四台均拉取官方 digest `01257a77…`，vLLM `0.1.dev25380+gf4c96184b`，Mooncake `0.3.14`，Dynamo 源码固定 `ec06c09e7232e24f6faeec4069acdc61e4379916` |
| Prefill | TP8/DCP8/EP8，MegaMoE、EPLB，32 序列，4096 分块阈值，0.97 显存比例 |
| Decode | TP8/DCP8，`latency_specialized` 与 ReplaySSM，128 序列，0.98 显存比例，CUDA Graph 每 24 行一个档，共 24–768 行 |
| KV | 两侧均启用 704-token 前缀匹配，使用 NIXL 与 Mooncake Store。共享内存预算每个 GPU rank 190 GiB，官方配置写作 `190GB` |
| 路由 | Dynamo `least-loaded`，会话亲和 1 秒 |
| 环境迁移 | NIXL 从 EFA/LIBFABRIC 改为 RoCE/UCX，Mooncake 使用 RoCE RDMA，模型及草稿从节点本地路径挂载 |
| 正式采样 | 与 InferenceX C640 吞吐模式一致，DSpark 5，synthetic acceptance length 3.81，仅实验回放 |

003 上的 etcd、NATS 和 Mooncake master 已启动，四台均可连接。独立 Mooncake 客户端验证 002 写入、005 跨机读取 1 MiB，字节校验通过。Mooncake master 实际收到 32 个 rank 注册，日志显示共享池容量约 5.94 TB。引擎因配方中的 4096-token store chunk 与 704-token 匹配单位未对齐，启用 TP8 每 rank 作用域的键格式，仍连接同一个共享池。原生基线和四副本采用实际验证，若直接比较 InferenceX 合成采样结果，报告会标明这一口径差异。 [Mooncake 跨机读取日志](../runs/rsi20261205-four/dynamo-2p2d/dynamo-store-read.log) · [渲染脚本](../benchmarks/render-dynamo-2p2d.py) · [启动脚本](../benchmarks/launch-dynamo-2p2d.py)

Dynamo `ec06c09` 已编译成 1.8.0 源码轮子，在四台官方镜像内验证导入成功。Frontend 在 003 的回环实验端口运行。每台 Decode 的八个 rank 均完成服务阶段的 Graph 捕获。日志记录 PIECEWISE 和 FULL 各完成 32 个档位，显存占每卡 **5.42 GiB**。较早的显存探测阶段记录为 5.26 GiB。初始化还执行了专用 CuTe 内核编译和 FlashInfer 自动调优。两台 Decode 分别于 10:15:21 和 10:15:36 完成模型注册，12:14 复查两台健康接口均为 HTTP 200。 [Dynamo 轮子 SHA-256](../runs/rsi20261205-four/dynamo-2p2d/wheels.sha256) · [实际 Graph 捕获记录](../runs/rsi20261205-four/dynamo-2p2d/dynamo-decode-graph-evidence.json)

网关验证通过。八条请求各有 5,863 个输入 token 和 48 个输出 token，全部收到完整流式响应。四台各完成四条对应阶段的请求。两台 Decode 各接收 3,104,440,320 字节 NIXL KV，传输失败为零。Dynamo 网关报告模型上下文上限为 1,048,576。 [长输入流式验证](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-gateway-smoke.json)

Dynamo 的 AgentX 并发搜索于 10:16:02 开始 C160 预热。10:30:18 完成 **1,776 条预热请求**，零取消、零报错，同刻进入种子 42 的 900 秒正式窗口。预热末段，Mooncake master 记录 **112,568 个键、1.61 TB 已用空间和 32 个客户端**。

正式窗口遥测按操作与状态汇总 Mooncake 的写入、回读、失败键数和传输字节，同时保留按来源区分的缓存 token 与 NIXL 计数。固定镜像源码显示，Store TP 重分片还会在 DCP 启用时退回 rank-local 键格式。即使把 4096 改为 704 的整数倍，在当前 DCP8 下也无法仅靠这一项开启重分片。 [窗口遥测脚本](../benchmarks/report_server_window.py)

### Dynamo 2P2D 并发结果

| 并发 | 输入 tok/s | 输出 tok/s | tok/s/GPU | tok/s/user | TTFT 均值 / P90 | TPOT 均值 / P90 | ITL 均值 / P90 | E2E 均值 / P90 | QPS | Prefill 缓存命中 | SLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 337,744 | 2,468.61 | 77.14 | 72.39 | 0.67 / 1.02 s | 7.24 / 8.48 ms | 7.24 / 8.48 ms | 7.58 / 15.77 s | 2.61 | 96.37% | 达标 |
| 160 | 608,229 | 5,282.18 | 165.07 | 38.88 | 1.35 / 2.20 s | 12.73 / 14.81 ms | 12.73 / 14.81 ms | 13.05 / 27.43 s | 5.76 | 94.85% | 达标 |
| 240 | 878,829 | 6,751.62 | 210.99 | 28.75 | 2.17 / 4.06 s | 14.98 / 18.69 ms | 14.98 / 18.69 ms | 15.28 / 33.30 s | 7.76 | 94.95% | 达标 |
| 320 | 962,195 | 7,349.48 | 229.67 | 12.91 | 5.39 / 11.01 s | 18.61 / 22.35 ms | 18.61 / 22.35 ms | 20.94 / 40.88 s | 8.77 | 94.86% | 达标 |
| 368 | 979,401 | 7,450.29 | 232.82 | 8.53 | 9.34 / 16.06 s | 18.50 / 21.51 ms | 18.50 / 21.51 ms | 25.28 / 47.69 s | 8.60 | 94.96% | 达标 |
| 371 | 973,983 | 7,511.37 | 234.73 | 8.11 | 9.83 / 16.54 s | 18.57 / 21.64 ms | 18.57 / 21.64 ms | 25.96 / 48.53 s | 8.62 | 94.82% | 达标 |
| 372 | 980,325 | 7,477.49 | 233.67 | 8.35 | 9.943 / 17.39 s | 18.52 / 21.58 ms | 18.52 / 21.58 ms | 25.82 / 47.31 s | 8.68 | 94.71% | 达标 |
| 373 | 976,146 | 7,517.99 | 234.94 | 8.22 | 9.80 / 16.61 s | 18.53 / 21.55 ms | 18.53 / 21.55 ms | 25.81 / 47.85 s | 8.66 | 94.72% | 达标 |
| 374 | 980,148 | 7,554.52 | 236.08 | 8.03 | 10.012 / 17.48 s | 18.46 / 21.50 ms | 18.46 / 21.50 ms | 25.94 / 47.91 s | 8.72 | 94.70% | 超标 |
| 380 | 981,706 | 7,629.91 | 238.43 | 7.50 | 10.98 / 18.85 s | 18.54 / 21.82 ms | 18.54 / 21.82 ms | 26.96 / 49.37 s | 8.81 | 94.54% | 超标 |
| 392 | 981,693 | 7,680.39 | 240.01 | 6.55 | 12.81 / 21.44 s | 18.68 / 21.88 ms | 18.68 / 21.88 ms | 28.70 / 50.95 s | 9.02 | 94.40% | 超标 |
| 416 | 975,492 | 7,741.71 | 241.93 | 5.29 | 15.84 / 27.43 s | 18.47 / 21.82 ms | 18.47 / 21.82 ms | 31.84 / 55.16 s | 8.94 | 94.27% | 超标 |
| 512 | 914,700 | 7,725.57 | 241.42 | 3.01 | 29.48 / 57.78 s | 18.00 / 21.35 ms | 18.00 / 21.35 ms | 44.86 / 80.51 s | 8.92 | 93.07% | 超标 |

### C64 同并发对照

| 部署 | 输入 tok/s | 输出 tok/s | 输出 tok/s/GPU | 交互 tok/s/user | TTFT 均值 / P90 | TPOT 均值 / P90 | E2E 均值 / P90 | QPS | 前缀缓存命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dynamo 2P2D | 337,744 | 2,468.61 | 77.14 | 72.39 | 0.67 / 1.02 s | 7.24 / 8.48 ms | 7.58 / 15.77 s | 2.61 | 96.37% |
| 四个独立 TP8 | 262,709 | 1,904.58 | 59.52 | 45.89 | 0.69 / 1.22 s | 11.65 / 16.52 ms | 8.26 / 16.47 s | 2.21 | 95.42% |

C64 下，Dynamo 的输入吞吐、每卡输出与 QPS 分别提高 **28.56%、29.61% 和 18.07%**，平均 TPOT 下降 **37.82%**。Dynamo 正式窗口导出 2,431 条成功、零报错，另有 4 条收尾取消。两台 Prefill 平均排队约 89 毫秒，两台 Decode 约 114 毫秒，四台均无 GPU KV 抢占。NIXL 失败和 KV 过期均为零。 [Dynamo C64 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/probe-c64-s42/summary.json) · [四个 TP8 C64 正式结果](../runs/rsi20261205-four/four-tp8/probe-c64-s42/summary.json)

### Dynamo 2P2D C160

C160 正式窗口导出 5,419 条成功请求及零错误，另有 25 条在途请求在收尾上限到达时取消。对 202 个根会话逐组留一，平均 TTFT 范围为 1.34–1.37 秒。平均端到端延迟为 13.05 秒，P90 为 27.43 秒。首个达标点已超过四个独立 TP8 的最高实测达标输出 131.90 tok/s/GPU，差值为 **25.15%**。两组采用各自配方，Dynamo 使用 InferenceX 合成接受，TP8 使用实际验证，该差值包含采样方式和部署配置的影响。C320 已于 10:47:33 开始预热。 [C160 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c160-s42/summary.json) · [AgentX 原始汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c160-s42/aiperf_artifacts/profile_export_aiperf.json) · [吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

| 节点与角色 | GPU 平均利用率 | 平均调度排队 | 主要 KV 路径 |
| --- | ---: | ---: | --- |
| 002 Prefill | 78.27% | 391 ms | Mooncake 回读 3.61 TB |
| 003 Prefill | 77.94% | 415 ms | Mooncake 回读 3.50 TB |
| 004 Decode | 98.69% | 178 ms | NIXL 接收 6.29 TB，单次均值 47.12 ms |
| 005 Decode | 100.00% | 182 ms | NIXL 接收 6.62 TB，单次均值 47.75 ms |

两台 Prefill 共查询约 5.81 亿输入 token。GPU 本地前缀命中 **36.32%**，共享 Mooncake 又补上 **58.53 个百分点**，合计 **94.85%**。两台 Decode 的 NIXL 传输失败和 KV 过期均为零。RoCE 单口 15 秒采样峰值约 38.92 Gbps，窗口内未记录收包错误和发送丢弃。 [C160 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

C160 正式请求覆盖的 93 个 master 样本中，共享池最高占用 **4.01 TB / 5.94 TB（67.6%）**，32 个客户端保持注册，内存驱逐尝试和成功计数均无增量。C320 从同一已预热的服务继续测量，新增每 15 秒的 master 容量、键数和驱逐记录，以确认正式窗口是否进入回收阶段。 [C160 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/dynamo-c160-mooncake-master.json)

### Dynamo 2P2D C240 与曲线拐点

C240 正式窗口导出 7,295 条成功、零错误，另有 33 条在途请求于收尾上限取消。补充 C64 和 C240 后，曲线的实测拐点从 C320 更新为 **C240**。C240 每卡输出 **210.99 tok/s/GPU**，P90 口径交互速度 **28.75 tok/s/user**，平均 TTFT **2.17 秒**。两台 Prefill 平均排队为 0.86 和 0.93 秒，两台 Decode 约 0.21 秒，四台均无 GPU KV 抢占。 [C240 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/probe-c240-s42/summary.json) · [更新后的吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

### Dynamo 2P2D C320

C320 预热期间四台主机的 `MemAvailable` 为 2,252–2,298 GiB。004 的 NUMA 0 仅约 18 GiB 空闲，但有约 1,097 GiB 非活跃文件页。后续若正式窗口显示容量回收限制命中率，评估扩池时同时核对各 NUMA 的分配和文件缓存变化。

C320 预热时，master 日志于 **11:07:41** 先记录批量写入分配空间不足，随后立即触发驱逐。触发日志的内存占用为 **93.90%**，高水位配置为 **95%**，同时记录 `need_mem_eviction=1`。11:07:47 样本记录首次成功驱逐和 **8,230 个被驱逐的键**。截至 11:09:17，累计 5 次成功驱逐、40,617 个键。此处的写入分配失败来自 Mooncake master，AgentX 预热同期继续返回请求。 [首次分配失败与驱逐日志](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c320-s42-mooncake-first-alloc-failure.log) · [C320 预热驱逐遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c320-s42-mooncake-warmup-eviction.json)

C320 的 3,548 条预热请求全部完成，零取消、零报错，11:13:41 进入 900 秒正式窗口。正式开始附近，master 快照的已用空间为 **5.50 TB**、32 个客户端正常注册，累计驱逐 15 次、120,294 个键，后续按正式窗口单独计算增量。

C320 通过均值 SLA，导出 8,241 条成功、零错误，60 条在途请求于收尾上限取消。对 384 个根会话逐组留一后，平均 TTFT 为 5.35–5.49 秒。相比 C160，每卡输出吞吐增加 **39.1%**，P90 口径的交互速度下降 **66.8%**。相比四个独立 TP8 的最高实测达标点 C236，每卡输出吞吐高 **74.1%**。两套配方采用不同的 DSpark 验证口径。搜索已进入 C512 预热。 [C320 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c320-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c320-s42/aiperf_artifacts/profile_export_aiperf.json) · [并发吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

| 节点与角色 | 平均 GPU 利用率 | 平均调度排队 | GPU KV 使用率 P50 / 峰值 | GPU KV 抢占 | KV 流量 |
| --- | ---: | ---: | ---: | ---: | --- |
| 002 Prefill | 95.45% | 1.77 s | 57.95% / 98.62% | 0 | Mooncake 回读 7.99 TB |
| 003 Prefill | 94.99% | 1.98 s | 54.66% / 93.19% | 0 | Mooncake 回读 8.35 TB |
| 004 Decode | 99.80% | 1.24 s | 96.67% / 99.86% | 33 | NIXL 接收 9.85 TB，单次均值 70.50 ms |
| 005 Decode | 99.93% | 3.58 s | 98.71% / 99.95% | 50 | NIXL 接收 10.08 TB，单次均值 65.32 ms |

C320 两台 Prefill 合计缓存命中 **94.86%**，其中 GPU 本地命中 **9.39%**，Mooncake 补充 **85.46 个百分点**。C160 的对应值为 36.32% 和 58.53 个百分点。Mooncake master 正式请求窗口覆盖 62 个采样，峰值 **5.56 TiB / 5.94 TiB（93.66%）**，新增 **36 次驱逐、294,045 个键、653 次写入分配失败**。两台 Decode 的 NIXL 失败和 KV 过期均为零，RoCE 单口 15 秒采样峰值为 **71.84 Gbps**。005 平均排队约为 004 的 2.88 倍，其中平均每份采样有 14.07 条为容量等待。后续可对照两台 Decode 的 GPU KV 利用率、抢占和等待，分别判断路由分布和 KV 容量的贡献。 [Mooncake master 正式窗口](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c320-s42-mooncake-master.json) · [四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

C320 中，005 的 Decode 前缀查询 token 比 004 多 **7.23%**，调度排队直方图的记录却少 **8.08%**。两种计数各自按窗口取差值，反映请求量与 token 量的节点分布。固定 Dynamo 提交里的 `least-loaded` 按活跃请求数选择，负载相同时随机分流。可用跟踪活跃 KV 块的策略验证分流变化，比较两台 Decode 的等待、抢占和整体达标吞吐。 [004 Decode 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c320-s42-node4-worker-28182-telemetry.json) · [005 Decode 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c320-s42-node5-worker-28182-telemetry.json) · [固定提交的最少在途路由实现](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/lib/router-plugins/builtin/src/router_modes/least_loaded.rs)

C320 按请求发出时刻分成三段，每段 5 分钟。平均 TTFT 依次为 **1.28、8.25、5.14 秒**，平均输入长度依次为 **79.2k、114.2k、128.1k token**。中间一段的 Prefill 平均排队为 3.49–3.83 秒，末段回落至 0.76–0.82 秒。005 Decode 的平均排队同期由 4.66 秒升至 5.03 秒，GPU KV 使用率中位数维持在 99% 以上。 [C320 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c320-s42/aiperf_artifacts/profile_export.jsonl) · [C320 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

按轨迹、位置、轮次和输入输出长度匹配 C160 与 C320 的成功请求，得到 322 对唯一记录。该组平均 TTFT 从 **1.70 秒**升至 **6.79 秒**，平均 ITL 从 **13.64 毫秒**升至 **19.88 毫秒**。 [C160 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c160-s42/aiperf_artifacts/profile_export.jsonl) · [C320 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c320-s42/aiperf_artifacts/profile_export.jsonl)

Decode 路由对照配置已用固定 Dynamo 镜像的 Frontend 和 Rust 配置解析器离线验收。该配置在 KV 路由中将 Prefill 指定为 `least-loaded`，Decode 按活跃 KV 块计量，沿用两侧 worker 参数、共享 Mooncake 容量和 Decode Graph 档位。继续完成官方配置的并发搜索后再安排上机对照。 [Decode 路由对照配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-decode-kv-load.json) · [固定提交的 Decode 路由评分实现](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/lib/router-plugins/builtin/src/default/scorer.rs)

### Dynamo 2P2D C368

C368 完成 4,070 条预热请求。正式窗口导出 8,088 条成功、零错误，87 条在途请求于收尾上限取消。平均 TTFT 和 TPOT 均达标，437 个根会话逐组留一后的平均 TTFT 为 9.27–9.44 秒。从 C320 到 C368，每卡输出增加 **1.37%**，P90 口径的交互速度下降 **33.95%**。 [C368 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c368-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c368-s42/aiperf_artifacts/profile_export_aiperf.json) · [并发吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

两台 Prefill 平均排队为 **4.76 秒和 4.77 秒**，等待请求峰值均为 70。两台 Decode 平均排队为 **3.24 秒和 3.50 秒**，GPU KV 使用率中位数约 98.4%–98.5%，合计发生 **109 次抢占**。NIXL 传输失败和 KV 过期均为零。Mooncake master 新增 33 次驱逐及 596 次写入分配失败，共回收 262,812 个键，峰值占用约 5.54 TiB。 [C368 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c368-s42-mooncake-master.json) · [C368 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

### Dynamo 2P2D C371

C371 正式窗口导出 8,102 条成功、零错误，77 条在途请求于收尾上限取消。平均 TTFT **9.834 秒**，439 个根会话逐组留一后的均值为 9.76–9.95 秒。对全部已发放请求计算时，这 77 条缺失请求的平均 TTFT 若超过 27.49 秒，整体均值将超过门槛。当前最高实测达标点为 **C371**，下一点为 C372。 [C371 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c371-s42/summary.json) · [C371 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c371-s42/aiperf_artifacts/profile_export.jsonl)

两台 Prefill 平均排队为 **5.00 秒和 5.33 秒**。两台 Decode 分别为 4.02 秒和 2.95 秒，各发生 55 次 GPU KV 抢占，NIXL 失败和 KV 过期均为零。Mooncake master 新增 32 次驱逐和 553 次写入分配失败。 [C371 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry) · [C371 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c371-s42-mooncake-master.json)

### Dynamo 2P2D C372

C372 正式窗口导出 8,161 条成功、零错误，92 条在途请求于收尾上限取消。平均 TTFT **9.943 秒**，441 个根会话逐组留一后的均值为 9.85–10.06 秒。若 92 条缺失请求的平均 TTFT 超过 15.09 秒，按所有已发放请求计算的均值将超过门槛。当前最高实测达标并发是 **C372**，最高达标每卡吞吐仍为 C371 的 **234.73 tok/s/GPU**，下一点为 C373。 [C372 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c372-s42/summary.json) · [C372 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c372-s42/aiperf_artifacts/profile_export.jsonl)

两台 Prefill 平均排队为 **5.35 秒和 5.51 秒**，Decode 分别为 2.96 秒和 3.59 秒。两台 Decode 共发生 87 次 GPU KV 抢占，NIXL 失败和 KV 过期均为零。Mooncake master 新增 33 次驱逐和 867 次写入分配失败。 [C372 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry) · [C372 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c372-s42-mooncake-master.json)

### Dynamo 2P2D C373

C373 正式窗口导出 8,145 条成功、零错误，77 条在途请求于收尾上限取消。对 444 个根会话逐组留一后的平均 TTFT 为 9.70–9.92 秒。种子 42 的相邻边界为 C373 达标、C374 超标，C373 同时得到该序列最高达标输出 234.94 tok/s/GPU。 [C373 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c373-s42/summary.json) · [C373 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c373-s42/aiperf_artifacts/profile_export.jsonl)

C373 的两台 Prefill 平均排队为 **5.19 和 5.70 秒**，两台 Decode 分别为 2.63 和 3.45 秒。两台 Decode 各发生 50 次 GPU KV 抢占，NIXL 失败和过期计数均为零。Mooncake master 新增 33 次驱逐及 587 次写入分配失败。 [C373 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry) · [C373 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c373-s42-mooncake-master.json)

### Dynamo 2P2D C374

C374 正式窗口导出 8,200 条成功、零错误，81 条在途请求于收尾上限取消。平均 TTFT 超标 **12 毫秒**。对 445 个根会话逐组留一后，均值为 **9.934–10.117 秒**。按根会话有放回抽样 10,000 次，C368、C374 和 C380 的重算均值中间 95% 分别为 **8.79–9.86 秒、9.44–10.59 秒、10.34–11.63 秒**。该范围反映各次已完成回放的重采样波动。C371 已启动，临近门槛的点后续以新种子复测。 [C368 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c368-s42/aiperf_artifacts/profile_export.jsonl) · [C374 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c374-s42/summary.json) · [C374 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c374-s42/aiperf_artifacts/profile_export.jsonl) · [C380 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c380-s42/aiperf_artifacts/profile_export.jsonl)

两台 Prefill 平均排队为 **5.61 秒和 5.71 秒**。两台 Decode 分别为 3.70 秒和 2.49 秒，合计发生 89 次 GPU KV 抢占。Mooncake master 新增 32 次驱逐及 615 次写入分配失败。NIXL 交接失败和 KV 过期均为零。 [C374 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry) · [C374 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c374-s42-mooncake-master.json)

### Dynamo 2P2D C380

C380 导出 8,282 条成功、零错误，91 条在途请求于收尾上限取消。平均 TTFT 超过门槛 0.98 秒，将缺少 TTFT 的请求按零计入后，均值下界仍为 **10.86 秒**。451 个根会话逐组留一后，均值为 10.88–11.08 秒。搜索范围缩至 C368–C380，C374 已启动。 [C380 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c380-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c380-s42/aiperf_artifacts/profile_export_aiperf.json)

两台 Prefill 平均排队为 **7.05 秒和 6.62 秒**。两台 Decode 分别为 2.09 秒和 3.53 秒，合计发生 92 次 GPU KV 抢占。NIXL 传输失败和 KV 过期均为零。Mooncake master 新增 34 次驱逐、270,172 个被驱逐的键和 573 次写入分配失败。 [C380 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c380-s42-mooncake-master.json) · [C380 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

### Dynamo 2P2D C392

C392 正式窗口导出 8,481 条成功、零错误，99 条在途请求于收尾上限取消。平均 TTFT **12.81 秒**，按所有已发放请求计算的均值下界仍为 **12.66 秒**。对 468 个根会话逐组留一，均值为 12.70–12.94 秒。相比 C368，每卡输出增加 **3.09%**，P90 口径的交互速度下降 **23.19%**。下一点为 C380。 [C392 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c392-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c392-s42/aiperf_artifacts/profile_export_aiperf.json)

两台 Prefill 平均排队为 **9.29 秒和 8.50 秒**，等待请求峰值均为 93。两台 Decode 的平均排队为 **2.35 秒和 2.70 秒**，GPU KV 使用率中位数均约 97.46%，合计发生 **82 次 GPU KV 抢占**。NIXL 传输失败和 KV 过期均为零。Mooncake master 新增 37 次驱逐、294,741 个被驱逐的键与 656 次写入分配失败。 [C392 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c392-s42-mooncake-master.json) · [C392 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

### Dynamo 2P2D C416

C416 完成全部 4,604 条预热请求。正式窗口导出 8,406 条成功、零错误，116 条在途请求于收尾上限取消。平均 TTFT 超过 10 秒，按所有已发放请求计算的均值下界仍为 **15.63 秒**。对 494 个根会话逐组留一后的均值为 15.73–16.00 秒。每卡输出比 C320 增加 **5.34%**，与 C512 相差约 **0.21%**。达标边界目前位于 C320 和 C416 之间，下一点为 C368。 [C416 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c416-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c416-s42/aiperf_artifacts/profile_export_aiperf.json)

002 和 003 的 Prefill 平均排队分别为 **11.54 和 11.43 秒**，等待请求峰值为 136 和 127。004 和 005 的 Decode 平均排队分别为 **3.47 和 2.66 秒**，GPU KV 使用率中位数为 **97.84% 和 98.51%**，合计 **111 次 GPU KV 抢占**。两台 Decode 的 NIXL 传输失败和 KV 过期均为零。主池 62 个样本中新增 36 次驱逐和 285,943 个被驱逐的键，峰值 5.57 TiB / 5.94 TiB。 [C416 Mooncake master 遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c416-s42-mooncake-master.json) · [C416 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

### Dynamo 2P2D C512

C512 的 5,677 条预热请求全部完成，零取消、零报错。正式窗口导出 8,389 条成功、零错误，293 条在途请求于收尾上限取消。平均 TTFT 超过 **10 秒**门槛。将缺少时延的 293 条请求按 0 毫秒计入所有已发放请求，平均 TTFT 下界仍为 **28.48 秒**。依次移除 584 个根会话中的任意一组，均值为 29.30–29.81 秒。与 C320 相比，C512 每卡输出增加 **5.1%**，输入吞吐下降 **4.9%**。搜索在 C320 与 C512 间继续，下一点为 C416。 [C512 正式结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c512-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c512-s42/aiperf_artifacts/profile_export_aiperf.json) · [并发吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

| 节点与角色 | 平均 GPU 利用率 | 平均调度排队 | 等待请求峰值 | GPU KV 抢占 | KV 流量 |
| --- | ---: | ---: | ---: | ---: | --- |
| 002 Prefill | 99.98% | 25.69 s | 233 | 1 | Mooncake 回读 8.12 TB |
| 003 Prefill | 99.73% | 26.98 s | 229 | 0 | Mooncake 回读 8.19 TB |
| 004 Decode | 98.33% | 1.40 s | 46 | 32 | NIXL 接收 10.06 TB，单次均值 65.92 ms |
| 005 Decode | 100.00% | 1.35 s | 38 | 28 | NIXL 接收 9.39 TB，单次均值 64.63 ms |

C512 两台 Prefill 的合计未命中输入为 **6,273 万 token**，比 C320 的 4,797 万高 **30.8%**。GPU 本地命中由 9.39% 降至 5.64%，共享 Mooncake 补充 87.43 个百分点。Mooncake master 新增 41 次驱逐、319,653 个被驱逐的键及 987 次写入分配失败，峰值约 5.53 TiB / 5.94 TiB。NIXL 传输失败和 KV 过期均为零，单条 RoCE 口 15 秒采样峰值约 49.36 Gbps。Prefill 启动日志确认分块阈值为 4,096，实际每步 token 总预算为 16,384。若边界附近复现两台 Prefill 同时排队，可单独提高该预算或扩充 Mooncake 池，分别验证计算批量和缓存回收的影响。 [Mooncake master 正式窗口](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry/search-c512-s42-mooncake-master.json) · [四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

C512 按请求发出时刻分成三段，平均 TTFT 依次为 **3.71、47.02、42.33 秒**，平均输入长度为 **71.2k、127.0k、114.7k token**。中间 5 分钟两台 Prefill 的平均调度排队分别达到 38.54 和 46.89 秒，各自 GPU 平均利用率均为 100%。末段两台 Prefill 的前缀命中率仍有 93.46% 和 94.38%，平均排队仍为 40.80 和 35.57 秒。 [C512 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c512-s42/aiperf_artifacts/profile_export.jsonl) · [C512 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-c640/telemetry)

按轨迹、位置、轮次及输入输出长度匹配，且要求接口所报缓存读取 token 数相同，C320 与 C416 有 **824 对**唯一记录，平均 TTFT 由 **6.88 秒**升到 **18.48 秒**，平均 ITL 由 19.97 降到 19.59 毫秒。C320 与 C512 的 **544 对**记录中，平均 TTFT 由 **6.49 秒**升到 **33.10 秒**。这些配对显示，输入输出长度及报告缓存读取量相同的请求也经历了更长的首 token 等待。 [C320 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c320-s42/aiperf_artifacts/profile_export.jsonl) · [C416 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c416-s42/aiperf_artifacts/profile_export.jsonl) · [C512 逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c512-s42/aiperf_artifacts/profile_export.jsonl)

Prefill 批量预算的首个对照取 **20,480 token**，在实测默认 16,384 上增加一个 4,096-token 分块的预算。C416 的两个 Prefill 平均等待请求数为 51.79 和 53.33，其中 47.97 和 49.85 为容量等待。此前原生 1P1D 将预算直接提高到 32,768 时，可用 GPU KV token 容量下降约 26%，本轮先用较小步幅测预算与 KV 容量。20,480 的配置在两台 Prefill 均已校验哈希，通过固定镜像的 Dynamo 和 vLLM 离线参数解析，模型配置的上下文上限为 1,048,576。正式验证在基线搜索结束后进行。 [Prefill 预算对照配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-prefill-b20480.json) · [历史 32,768 预算实测](../observability/iterations/rsi20261204-native-pd-prefill-b32768.json)

服务端遥测按正式回放请求的首个开始时间和最后一个已导出结束时间截取，覆盖这些请求的收尾排空。例如 C224 的遥测覆盖约 929 秒，AgentX 的发压窗口为 900 秒。均值 SLA 使用正式回放中有对应时延的成功请求。

| 部署 | 路由与缓存 | DSpark 草稿 token |
| --- | --- | ---: |
| 四个独立 TP8 | 按会话分流，每台有独立的 GPU KV 和 2 TiB 本机 Mooncake CPU 池 | 4 |
| Dynamo 2P2D | 采用 InferenceX C640 的最少在途路由和 1 秒会话亲和。四台连接同一 Mooncake 池，P 到 D 通过 NIXL/UCX 交接当次 KV | 5 |

本轮比较两套可运行配方的整体效果。CPU 缓存、路由和 DSpark 设置随配方变化。若两者存在容量差距，按单项复测判断各因素的贡献。 [实验任务](../AGENTS.md) · [并发搜索方法](../benchmarks/concurrency-search-20261204.md)

拆分 Prefill 和 Decode 可以减少长输入对解码节奏的干扰，并让两阶段分别调参。DistServe 的达标吞吐收益包含对两阶段资源、并行方式和网络放置的联合选择；本轮固定每个 worker 一台八卡机器，采用 2P2D 作为部署对照。 [vLLM PD 分离文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/) · [DistServe 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

此前两机 C20 已观察到拆分的解码收益。四机满载比较取决于分开的两组 worker 能否同时维持吞吐。历史原生 vLLM 2P2D 的 C80 中，两台 Prefill 平均排队分别为 27.87 秒和 5.01 秒，NIXL 单次交接均值约 21 毫秒，采样期间七条链路均有流量。原生 C70 的 Decode TPOT P50 为 7.25 毫秒，P90 为 108.55 毫秒。 [原生 C80 遥测](../runs/rsi20261205-four/native-2p2d/telemetry) · [原生 C70 批量采样](../runs/rsi20261205-four/native-2p2d/telemetry/decode-tokens-per-step.json)

## Dynamo 2P2D 优化对照

### Prefill 每步预算 20,480 token

20:04 后在 002 和 003 重新启动 Prefill，Decode、Dynamo Frontend 和 Mooncake master 保持原运行实例。两台新 Prefill 日志都确认每步预算由实测默认 **16,384** 提高至 **20,480**。单台 Prefill 的 GPU KV 容量由 **8,985,713** 降至 **8,465,503 token（−5.79%）**，对应可用 KV 显存由 25.22 GiB 降至 24.76 GiB。四台健康检查成功，Mooncake 恢复 32 个客户端和 5.94 TiB 注册容量。8 条长输入流式验证全部通过，两台 Decode 各收到 3,104,440,320 字节 NIXL KV，传输失败为零。 [对照配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-prefill-b20480.json) · [两台 Prefill 启动日志](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/telemetry/prefill-startup.log) · [长输入流式验证](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/telemetry/dynamo-2p2d-prefill-b20480-gateway-smoke.json)

C380 于 20:12:56 开始预热，沿用种子 42、每路追加 10 条预热请求和 900 秒正式窗口。官方配方的 C380 平均 TTFT 为 10.98 秒，平均 TPOT 为 18.54 毫秒。此次 Prefill 重启会清空其 GPU 缓存，正式窗口继续记录两台 Prefill 的总前缀命中和共享池状态。 [官方配方 C380](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c380-s42/summary.json)

| C380 | 输入 tok/s | 输出 tok/s/GPU | TTFT 均值 / P90 | TPOT 均值 / P90 | Prefill 缓存命中 | 均值 SLA |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16,384 官方配方 | 981,706 | 238.43 | 10.98 / 18.85 s | 18.54 / 21.82 ms | 94.54% | 超标 |
| 20,480 预算对照 | 988,779 | 238.45 | 11.07 / 18.68 s | 18.63 / 21.95 ms | 94.62% | 超标 |

20,480 预算版的 C380 每卡输出变化 **+0.007%**，平均 TTFT 增加 **90 毫秒**。两台 Prefill 平均排队为 **6.88 和 6.87 秒**，官方配方为 **7.05 和 6.62 秒**。两台 Decode 合计 101 次抢占，NIXL 失败和 KV 过期均为零。正式窗口开始时，官方配方和 20,480 预算版的共享池占用分别为 **5.29 和 5.48 TiB**。20,480 预算版在 C380 仍超标，C368 已开始复核。 [20,480 C380 结果](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c380-s42/summary.json) · [20,480 C380 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/telemetry) · [对比吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

C380 按轨迹、位置、轮次、输入输出长度及接口报告的缓存读取 token 数匹配后，共得到 **1,914 对**唯一记录。该组平均 TTFT 从 **10.988** 秒到 **11.008** 秒，平均 ITL 从 **18.827** 毫秒到 **18.865** 毫秒。 [官方配方逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c380-s42/aiperf_artifacts/profile_export.jsonl) · [20,480 预算逐请求记录](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c380-s42/aiperf_artifacts/profile_export.jsonl)

20,480 预算版的 C368 达标，平均 TTFT **9.20 秒**、平均 TPOT **18.55 毫秒**、输出 **233.04 tok/s/GPU**，相比官方 C368 的 **9.34 秒、18.50 毫秒、232.82 tok/s/GPU**，TTFT 降低约 132 毫秒，每卡输出增加 **0.09%**。两台 Prefill 的平均排队由 4.76 和 4.77 秒降至 4.32 和 4.44 秒，两台 Decode 的平均排队分别为 3.35 和 3.71 秒，NIXL 失败和 KV 过期均为零。C374 正在复核是否跨过原配方边界。 [20,480 C368 结果](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c368-s42/summary.json) · [官方 C368 结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c368-s42/summary.json)

20,480 预算版的 C374 **达标**，平均 TTFT **9.950 秒**，比官方 C374 低 62 毫秒，每卡输出从 **236.08** 到 **234.30 tok/s/GPU**。在种子 42 下，实测达标并发至少由 C373 提至 C374。对 445 个根会话逐组留一，平均 TTFT 为 9.85–10.06 秒。96 条在途请求于收尾时取消，若其平均 TTFT 超过 14.30 秒，计入所有已发放请求后的均值将越过 10 秒。下一点为 C377。 [20,480 C374 结果](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c374-s42/summary.json) · [官方 C374 结果](../runs/rsi20261205-four/dynamo-2p2d-c640/search-c374-s42/summary.json)

20,480 预算版的 C377 平均 TTFT 为 **10.51 秒**，平均 TPOT **18.60 毫秒**，每卡输出 **236.88 tok/s**。正式窗口导出 8,282 条成功、零报错，另有 89 条收尾取消。对 448 个根会话逐组留一后，平均 TTFT 为 10.44–10.63 秒。两台 Prefill 平均排队 6.39 和 5.92 秒，两台 Decode 发生 96 次 GPU KV 抢占。 [20,480 C377 结果](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c377-s42/summary.json) · [20,480 C377 四节点遥测](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/telemetry)

20,480 预算版的 C375 平均 TTFT 为 **10.25 秒**，平均 TPOT **18.59 毫秒**，每卡输出 **237.60 tok/s**。8,273 条请求成功、零报错，另有 90 条收尾取消。对 445 个根会话逐组留一后，平均 TTFT 为 10.17–10.35 秒。种子 42 的相邻边界为 **C374 达标、C375 超标**。相对官方预算版的 C373，达标并发增加 1，每卡达标输出由 234.94 降至 234.30 tok/s（−0.27%）。 [20,480 C375 结果](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-c375-s42/summary.json) · [20,480 预算版搜索索引](../runs/rsi20261205-four/dynamo-2p2d-prefill-b20480/search-points.json)

## Dynamo 2P2D 多模态复测

两台 Prefill 与两台 Decode 均启用 `--enable-multimodal`，Decode 加上 `--enable-mm-embeds`。Prefill 仍按每步 16,384 token 调度。两台 Decode 实际捕获各 32 档 PIECEWISE 和 FULL CUDA Graph。Mooncake 有 32 个 rank 客户端，注册容量 5.94 TiB。八条带图长输入均返回了预期颜色，两台 Decode 各接收 2.99 GB NIXL KV，传输失败为零。 [多模态配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-multimodal.json) · [启动遥测](../runs/rsi20261205-four/dynamo-2p2d-multimodal/telemetry/startup.json) · [图像验证](../runs/rsi20261205-four/dynamo-2p2d-multimodal/telemetry/dynamo-2p2d-multimodal-image-smoke.json)

| 负载 | 并发 | 输出 tok/s/GPU | QPS | 平均 TTFT | 平均 TPOT | SLA |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AgentX 393 条文本轨迹 | C240 | 209.97 | 7.76 | 2.254 s | 14.86 ms | 达标 |
| AgentX 393 条文本轨迹 | C373 | 231.85 | 8.56 | 10.668 s | 18.20 ms | 超标 |
| AIPerf 单轮合成图文 | C240 | 290.94 | 72.73 | 1.456 s | 14.46 ms | 达标 |
| AIPerf 单轮合成图文 | C373 | 290.18 | 72.55 | 3.292 s | 14.44 ms | 达标 |

所有正式窗口均为 900 秒。图文每条带一张 512×512 JPEG，文本目标长度 2,048 token，输出上限 128。C240、C373 图文分别完成 65,669 和 65,631 条请求，零报错、零取消。C373 相对 C240 的输出变化为 −0.26%，平均首字延迟为 2.26 倍。 [图文 C240 汇总](../runs/rsi20261205-four/dynamo-2p2d-multimodal/image-240-20261206T182202Z/summary.json) · [图文 C373 汇总](../runs/rsi20261205-four/dynamo-2p2d-multimodal/image-373-20261206T183901Z/summary.json)

相对同并发文本基线，C240 每卡输出下降 0.48%，平均 TTFT 增加 79 毫秒。C373 每卡输出下降 1.31%，平均 TTFT 增加 866 毫秒，两台 Prefill 平均排队从 5.19、5.70 秒升至 6.04、6.41 秒。按轨迹位置、轮次、输入输出长度和缓存读取量匹配的 1,542 对 C373 请求中，平均 TTFT 增加 792 毫秒，配对差值中位数为 343 毫秒。多模态 C373 的 443 个根会话逐组留一后，平均 TTFT 仍在 10.55–10.79 秒。 [文本 C240 汇总](../runs/rsi20261205-four/dynamo-2p2d-multimodal/probe-c240-s42/summary.json) · [文本 C373 汇总](../runs/rsi20261205-four/dynamo-2p2d-multimodal/probe-c373-s42/summary.json) · [完整指标与部署手册](dynamo-2p2d-deployment.md)

### Prefill 扩大 Mooncake 注册段

两台 Prefill 的 Mooncake 段由每 rank 190 GiB 增至 270 GiB，两台 Decode 使用每 rank 190 GiB。32 个客户端合计注册 7.1875 TiB。两台 Prefill 的 GPU KV 容量实测各为 8,614,343 token，完成注册后主机可用内存为 1,634–1,658 GiB。扩容后八条长文本和八条带图的流式验证均通过。 [Prefill 配置](../runs/rsi20261205-four/dynamo-2p2d/dynamo-2p2d-multimodal-mooncake-p270.json) · [扩容后的图像验证](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/telemetry/dynamo-2p2d-multimodal-mooncake-p270-image-smoke.json)

C373 文本回放的平均 TTFT 从 10.668 降至 **10.459 秒（−1.96%）**，每卡输出从 231.85 升至 **235.09 tok/s（+1.40%）**。平均 TPOT 为 18.28 毫秒，SLA 仍因 TTFT 超标。Mooncake 驱逐从 34 次降至 26 次，写入分配失败从 632 次到 638 次。1,846 对按轨迹位置、长度与缓存读取量匹配的请求中，平均 TTFT 改善 147 毫秒。正式窗口 8,098 条成功、零报错，73 条在收尾时取消。 [C373 正式结果](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-c373-s42/summary.json) · [Mooncake 窗口遥测](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/telemetry/probe-c373-s42-mooncake-master.json)

C368 文本回放 **达标**，平均 TTFT **9.818 秒**，P90 **16.475 秒**，平均 TPOT **18.17 毫秒**，输出 **233.22 tok/s/GPU**。正式窗口导出 7,980 条成功、零报错，81 条在收尾时取消。该点平均 TTFT 距门槛 182 毫秒。 [C368 正式结果](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-c368-s42/summary.json) · [C368 窗口遥测](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/telemetry/probe-c368-s42-mooncake-master.json)

C370 文本回放 **超标**，平均 TTFT **10.451 秒**，P90 **17.550 秒**，平均 TPOT **18.26 毫秒**，输出 **232.99 tok/s/GPU**。正式窗口导出 7,986 条成功、零报错，79 条在收尾时取消。 [C370 正式结果](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-c370-s42/summary.json) · [C370 窗口遥测](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/telemetry/probe-c370-s42-mooncake-master.json)

C369 文本回放 **超标**，平均 TTFT **10.688 秒**，P90 **18.208 秒**，平均 TPOT **18.21 毫秒**，输出 **231.51 tok/s/GPU**。正式窗口导出 7,990 条成功、零报错，84 条在收尾时取消。7.1875 TiB 多模态配置在种子 42 的相邻实测边界为 **C368 达标、C369 超标**，最高达标输出为 **233.22 tok/s/GPU**。 [C369 正式结果](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-c369-s42/summary.json) · [扩池实测索引](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-points.json)

扩池配置的低并发补点 C64 **达标**，平均 TTFT **0.666 秒**，平均 TPOT **7.20 毫秒**，每卡输出 **79.68 tok/s**，AgentX 端到端归一化 P90 交互速度 **74.31 tok/s/user**。正式窗口导出 2,382 条成功、零报错，2 条在收尾时取消。 [C64 正式结果](../runs/rsi20261205-four/dynamo-2p2d-multimodal-mooncake-p270/probe-c64-s42/summary.json) · [最终吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

## 实验资源释放

北京时间 2026-12-07 06:55 清理租约。06:55:52–06:55:53 逐台确认 002、003、004、005 共 32 张 GPU 的显存占用均为 0 MiB。四台均无计算进程、运行中的租约容器、活动实验服务或实验端口监听。 [逐台释放记录](../runs/rsi20261205-four/lease-release-audit.json)

## 4P5D 配方与本地 2P2D 参数

| 参数 | 官方 B300 C640 参考 | 本地原生 vLLM 2P2D 基线 |
| --- | --- | --- |
| 节点 | 4P5D，72 张 B300 | 2P2D，32 张 L20D，P 为 003/002，D 为 004/005 |
| Prefill | TP8/DCP8/EP8，MegaMoE，eager，32 序列，分块 4096，EPLB | 保留并行、算子、序列上限和固定分块，EPLB 关闭 |
| Decode | TP8/DCP8，`latency_specialized`、ReplaySSM，128 序列 | 相同 |
| P / D 显存比例 | 0.97 / 0.98 | 0.97 / 0.96 |
| DSpark 草稿与验证 | 5，block 验证 | 2，block 验证 |
| D CUDA Graph 捕获 | 24 到 768，每档 24 | 12 到 60，每档 12 |
| KV 与 KDA 精度 | FP8 MLA KV、MXFP4 indexer key、FP32 KDA state | 相同 |
| Prefill 和 Decode 的 indexer logits | BF16 | 现场镜像默认值 |
| 前缀缓存 | 两侧开启，`prefix-match-unit=704`，共享 Mooncake host 池 | P GPU 本地缓存，D 使用当次交接，匹配粒度用镜像默认值 |
| KV 交接 | NIXL/LIBFABRIC，AWS EFA | NIXL/UCX，RoCE v2，GID 3，使用四台共同在线的链路 |
| 流式返回间隔 | 10 | 1 |

本地四个 worker 启动日志确认 `max-model-len=1048576`、`max-num-batched-tokens=16384`。现场镜像提供 `--prefix-match-unit`。4P5D 的 704-token 粒度依赖参考镜像的两个 SWA 细粒度命中开关。后续评估粒度前需先读取现场草稿 KV 分组的块大小。固定镜像支持 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`，可在 P 端独立试验更大的 logits 工作预算。 [官方 4P5D 配方](https://github.com/vllm-project/vllm/blob/main/recipes/models/moonshotai/Kimi-K3.1-Pro.yaml) · [本地启动脚本](../benchmarks/launch-native-1p1d.sh) · [四节点启动日志核验](../runs/rsi20261205-four/native-runtime-limits.json)

## RoCE 预检

12 月 6 日 03:29 发现 003 的 `mlx5_bond_7` 处于 `DOWN`。内核记录显示，两条 400G 成员口 `reth14`、`reth15` 同在 12 月 5 日 23:12:59 失去载波。两端口的 PCIe 功能仍可读，网卡端点协商为 64 GT/s ×16。模块 EEPROM 查询返回 I/O 错误，故障位置待进一步确认。四台共同在线的是 `mlx5_bond_0` 至 `mlx5_bond_6`。C236 和 C238 的四副本正式请求遥测中，RoCE 收发数据计数均无增量。切换 2P2D 时重新检查链路并记录实际启用列表。 [四机 RoCE 预检](../runs/rsi20261205-four/roce-preflight-20261206-0329.json)

## 两机结果提供的线索

此前 C20 固定分块实验中，1P1D 的输出吞吐为 805.94 tok/s，双 TP8 为 750.08 tok/s。1P1D 平均 TPOT 从 10.06 降至 6.87 ms，平均 TTFT 从 0.55 升至 1.66 秒。D 侧约 100% 的远程 KV 命中反映同一请求的 P→D 交接，跨轮对话的复用看 P 侧或副本本地前缀命中。 [C20 配方对比](topology-comparison.md)

两份 C20 请求记录按来源轨迹、任务位置、轮次、子任务深度及请求类型配对。956 对唯一匹配的已完成请求有相同输出 token 数，1P1D 的平均 TPOT 低 33.7%，平均端到端延迟低 12.6%。输入和输出 token 数均相同的 316 对中，端到端延迟仍低 9.7%。配对覆盖两轮共同完成的请求，每轮的并发背景负载随回放进度变化。 [双 TP8 请求记录](../runs/rsi20261203-c20/e01-seed42/profile_export.jsonl) · [固定分块 1P1D 请求记录](../runs/rsi20261203-c20/e03-dspark2-seed42/profile_export.jsonl)

同一 1P1D 并发搜索从 C40 加至 C48 时，P 平均调度排队从 5.61 秒升至 11.11 秒，P 本地前缀命中率约从 83% 降至 79%。C48 的 D 平均排队为 0.30 秒，NIXL 单次传输均值约 0.10 秒，窗口内传输失败为零。这一轮首先触及 Prefill 排队限制。四机实验继续检查扩为两台 P 后该限制是否缓解，同时测量各 RoCE 口和传输计数。 [C40 Prefill 遥测](../runs/rsi20261204-concurrency/pd-baseline-reduced-900/telemetry/search-c40-s42-worker-28181-telemetry.json) · [C48 Prefill 遥测](../runs/rsi20261204-concurrency/pd-baseline-reduced-900/telemetry/search-c48-s42-worker-28181-telemetry.json) · [C48 Decode 遥测](../runs/rsi20261204-concurrency/pd-baseline-reduced-900/telemetry/search-c48-s42-worker-28182-telemetry.json)

C48 的 P 等待数峰值为 41，运行数采样峰值为 10，低于配置上限 32，KV 使用率采样峰值为 28.3%。若 2P2D 重现这种队列形态，优先复测分块、前缀复用和留给每轮 Prefill 的 token 预算。 [C48 Prefill 遥测](../runs/rsi20261204-concurrency/pd-baseline-reduced-900/telemetry/search-c48-s42-worker-28181-telemetry.json)

## 四机正式测量

| 部署 | 并发 | 平均 TTFT（s） | 平均 TPOT（ms） | tok/s/user | tok/s/GPU | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 四个 TP8 | 64 | 0.69 | 11.65 | 45.89 | 59.52 | 通过 |
| 四个 TP8 | 128 | 1.32 | 18.34 | 28.72 | 113.07 | 通过 |
| 四个 TP8 | 192 | 4.99 | 21.21 | 11.90 | 120.91 | 通过 |
| 四个 TP8 | 224 | 8.58 | 21.56 | 8.07 | 125.31 | 通过 |
| 四个 TP8 | 232 | 9.38 | 22.00 | 7.89 | 127.10 | 通过 |
| 四个 TP8 | 236 | 9.93 | 21.85 | 7.93 | 131.90 | 通过，接近门槛 |
| 四个 TP8 | 237 | 9.68 | 22.42 | 7.85 | 128.72 | 通过，种子 42 的最大实测通过值 |
| 四个 TP8 | 238 | 11.43 | 21.45 | 6.08 | 125.59 | TTFT 超标 |
| 四个 TP8 | 240 | 11.30 | 22.50 | 6.54 | 126.01 | TTFT 超标 |
| 四个 TP8 | 256 | 18.75 | 20.48 | 4.62 | 120.04 | TTFT 超标 |
| 原生 2P2D | 40 | 1.77 | 6.59 | 59.21 | 45.89 | 通过 |
| 原生 2P2D | 60 | 9.46 | 6.88 | 11.82 | 46.15 | 通过，接近门槛 |
| 原生 2P2D | 70 | 9.73 | 34.61 | 7.27 | 28.82 | 通过，接近 TTFT 门槛 |
| 原生 2P2D | 71 | 11.12 | 39.62 | 7.39 | 24.62 | TTFT 超标，种子 42 的相邻失败点 |
| 原生 2P2D | 72 | 10.93 | 42.22 | 7.29 | 24.07 | TTFT 超标 |
| 原生 2P2D | 75 | 11.71 | 34.23 | 7.36 | 31.19 | TTFT 超标 |
| 原生 2P2D | 80 | 18.67 | 7.33 | 5.64 | 55.17 | TTFT 超标 |

种子 42 的相邻实测边界是四副本 C237 通过、C238 超标，原生 2P2D C70 通过、C71 超标。在各自实测范围内，最高达标输出为四副本 C236 的 131.90 tok/s/GPU 和原生 C60 的 46.15 tok/s/GPU。原生基线的最高达标并发比四副本少 70.5%。这些结果来自切换 Dynamo 前的运行。 [四副本搜索索引](../runs/rsi20261205-four/four-tp8/search-points.json) · [原生 2P2D 搜索索引](../runs/rsi20261205-four/native-2p2d/search-points.json)

四个 TP8 在 C192 的 GPU 前缀命中占查询 token 的 45.38%，本机 Mooncake 又补上 48.31 个百分点，合计 93.68%（按原始计数计算）。C256 的 GPU 命中降至 25.77%，本机 Mooncake 命中占 68.15%，合计仍有 93.92%，但平均 TTFT 已超过门槛。这些数据来自各 worker 正式窗口的 `prefix_cache_queries_total`、`prefix_cache_hits_total` 和 `external_prefix_cache_hits_total` 增量，先汇总 token 数再求比例。 [四机逐 worker 遥测](../runs/rsi20261205-four/four-tp8/telemetry)

C224 中四个副本各承担 23.0%–26.6% 的查询 token，平均等待请求数却为 2.64–19.85。等待最多的 002 的 GPU 前缀命中率为 15.66%，等待最少的 004 为 52.91%。对 C224 的 263 个根会话逐组留一，重算平均 TTFT 得到 8.43–8.73 秒。该范围描述本次回放对单个根会话的敏感度。 [C224 逐请求记录](../runs/rsi20261205-four/four-tp8/search-c224-s42-attempt2/aiperf_artifacts/profile_export.jsonl) · [C224 002 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c224-s42-attempt2-node2-worker-28182-telemetry.json) · [C224 004 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c224-s42-attempt2-node4-worker-28183-telemetry.json)

C224 首次运行在预热连接断开后提前退出。按相同配置重跑完成了正式窗口，通过均值门槛。四台各八条 RoCE 口在回放遥测窗口内各采样 62 次，收发数据计数均无增量。 [C224 首次预热日志](../runs/rsi20261205-four/four-tp8/search-c224-s42/agentx.log) · [C224 正式结果](../runs/rsi20261205-four/four-tp8/search-c224-s42-attempt2/summary.json)

C240 的四台 GPU 平均利用率为 99.0%–99.6%，各副本平均等待请求数为 3.94–24.05。从 C224 加压至 C240，每卡吞吐增加 0.56%，平均 TTFT 增加 31.79% 并超过 10 秒。种子 42 的搜索边界为 C237 通过、C238 超标。对根会话逐组留一复核时，C232 的平均 TTFT 在 9.25–9.66 秒，C236 为 9.81–10.09 秒，C237 为 9.54–9.90 秒，C238 为 11.26–11.71 秒。完整窗口的均值用于本轮判定，边界将用新种子复测。 [C236 正式结果](../runs/rsi20261205-four/four-tp8/search-c236-s42/summary.json) · [C237 正式结果](../runs/rsi20261205-four/four-tp8/search-c237-s42/summary.json) · [C238 正式结果](../runs/rsi20261205-four/four-tp8/search-c238-s42/summary.json) · [C240 正式结果](../runs/rsi20261205-four/four-tp8/search-c240-s42/summary.json)

C240 的 279 个根会话逐组留一后，平均 TTFT 在 11.12–11.51 秒，均超过门槛。按来源轨迹、任务位置和轮次进行配对，输入和输出 token 数均相同的 786 对请求中，平均 TTFT 从 9.80 秒增至 11.74 秒。这些配对来自两轮中共同完成的请求。 [C224 请求记录](../runs/rsi20261205-four/four-tp8/search-c224-s42-attempt2/aiperf_artifacts/profile_export.jsonl) · [C240 请求记录](../runs/rsi20261205-four/four-tp8/search-c240-s42/aiperf_artifacts/profile_export.jsonl)

用逐请求关联 ID 和代理的会话哈希还原副本分配后，C224 至 C240 的平均 TTFT 变化最明显的是 005，由 7.32 秒升至 19.06 秒。同期该节点平均等待数从 9.06 升至 17.31。003 在 C240 仍为 2.73 秒，表明队列压力在副本间分布不均。 [四副本路由](../benchmarks/replica_proxy.py) · [C224 005 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c224-s42-attempt2-node5-worker-28184-telemetry.json) · [C240 005 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c240-s42-node5-worker-28184-telemetry.json)

C236 的四台 GPU 平均利用率为 97.4%–99.4%，各副本约占成功请求输出 token 的 22.9%–27.0%。相比 C232，002、004 和 005 的输出 token 数增加，003 减少。按会话哈希还原副本后，C236 的 002 平均 TTFT 为 20.76 秒，004 为 4.36 秒，同期平均等待数分别为 22.13 和 5.27。整体均值达标时，两台的首 token 等待仍相差较大。 [C236 逐请求记录](../runs/rsi20261205-four/four-tp8/search-c236-s42/aiperf_artifacts/profile_export.jsonl) · [C236 002 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c236-s42-node2-worker-28182-telemetry.json) · [C236 004 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c236-s42-node4-worker-28183-telemetry.json)

补入 C64 后，达标 Pareto 前沿按两轴归一化后的端点连线检测到实测拐点 C128。C128 达到 113.07 tok/s/GPU 和 28.72 tok/s/user。它达到最高达标吞吐点 C236 的 85.7%，交互速度是 C236 的 3.62 倍。种子 42 的最大达标并发是 C237，每卡吞吐为 128.72 tok/s/GPU。 [C64 补测](../runs/rsi20261205-four/four-tp8/probe-points.json) · [吞吐曲线](../runs/rsi20261205-four/throughput-tradeoff.png)

### 种子 43 边界复测

在同样的 900 秒窗口和预热规则下，C237 的平均 TTFT 由种子 42 的 9.68 秒升至 13.70 秒，平均 TPOT 为 22.56 毫秒，输出为 121.12 tok/s/GPU，交互速度为 5.56 tok/s/user。C238 的平均 TTFT 为 14.80 秒，平均 TPOT 为 21.34 毫秒，输出为 116.26 tok/s/GPU，交互速度为 4.72 tok/s/user。两档均超过 TTFT 门槛。逐组移除一个根会话重算时，C237 的平均 TTFT 为 13.60–14.09 秒，C238 为 14.62–15.12 秒。种子 42 的 C237 为该种子下的实测最大通过并发，种子 43 的这两档仅检验其边界稳定性。 [C237 种子 43](../runs/rsi20261205-four/four-tp8-confirm/probe-c237-s43/summary.json) · [C238 种子 43](../runs/rsi20261205-four/four-tp8-confirm/probe-c238-s43/summary.json)

C237 在种子 43 的四副本总前缀命中率仍分布于 93.39%–94.03%。其中 004 和 005 的平均等待请求数分别从 8.68、7.82 升至 20.47、17.02，002 则从 24.11 降至 15.79。整体缓存命中接近时，副本间的队列分布仍会随回放变化。 [C237 004 种子 42 遥测](../runs/rsi20261205-four/four-tp8/telemetry/search-c237-s42-node4-worker-28183-telemetry.json) · [C237 004 种子 43 遥测](../runs/rsi20261205-four/four-tp8-confirm/telemetry/probe-c237-s43-node4-worker-28183-telemetry.json)

## 原生 vLLM 2P2D 启动

12 月 6 日 05:35 停止四副本实验容器，四台共 32 张 GPU 均复核为 0 MiB 后启动原生 vLLM 的两个 Prefill、两个 Decode 和代理。复测确认 `mlx5_bond_7` 在 003 仍无载波，四个 worker 的 `UCX_NET_DEVICES` 均选择 `mlx5_bond_0` 至 `mlx5_bond_6`。 [切换前显存核验](../runs/rsi20261205-four/four-tp8/release) · [启用的 RoCE 链路](../runs/rsi20261205-four/roce-native-selected.json) · [实际启动配置](../runs/rsi20261205-four/native-2p2d-deployment.json)

05:52 四个 worker 均通过健康检查。四条 P→D 路径各成功生成测试结果，Decode 侧 NIXL 接收计数各增加 822,099,968 字节。统一代理通过流式响应、结构化工具调用和 87,485 token 长输入验证。AgentX 由 C80 开始搜索，05:52:36 启动预热。 [四条 KV 路径验证](../runs/rsi20261205-four/smoke/native-2p2d-kv-paths.json) · [代理冒烟](../runs/rsi20261205-four/smoke/native-2p2d-proxy-smoke.json)

### 原生 2P2D C80

C80 的平均 TTFT 为 18.67 秒，P50 为 1.13 秒，P90 为 59.45 秒。平均 TPOT 为 7.33 毫秒，输入和输出吞吐分别为 190,928 tok/s 和 1,765.54 tok/s。共导出 1,781 个成功请求、4 个错误，另有 35 个排空取消请求。C80 超过 TTFT 门槛。 [C80 正式结果](../runs/rsi20261205-four/native-2p2d/search-c80-s42/summary.json) · [AgentX 汇总](../runs/rsi20261205-four/native-2p2d/search-c80-s42/aiperf_artifacts/profile_export_aiperf.json)

| 节点与角色 | GPU 平均利用率 | 平均等待请求数 | 平均调度排队 | P 本地前缀命中率 |
| --- | ---: | ---: | ---: | ---: |
| 002 Prefill | 82.53% | 26.13 | 27.87 s | 69.28% |
| 003 Prefill | 57.53% | 5.25 | 5.01 s | 84.15% |
| 004 Decode | 100.00% | 0.07 | 68 ms | — |
| 005 Decode | 99.95% | 0.08 | 68 ms | — |

两台 P 合计复用 77.64% 的查询 token。两台 D 合计记录约 4.08 TB 的 NIXL 交接，单次均值约 21 ms，失败与 KV 过期计数均为零。七条 RoCE 链路都有流量，15 秒采样的单链路最高速率为 17.14 Gbps。C80 的首要延迟限制出现在 P 端，002 的排队最明显。后续优先比较 Prefill 会话路由、缓存复用和固定分块。 [C80 四机遥测](../runs/rsi20261205-four/native-2p2d/telemetry)

### 原生 2P2D C40

C40 达标，平均 TTFT 为 1.77 秒，平均 TPOT 为 6.59 毫秒。输入吞吐为 189,653 tok/s，输出吞吐为 1,468.34 tok/s。002、003 的 P 平均调度排队为 0.84 秒、0.35 秒，GPU 平均利用率为 34.76%、32.91%，本地前缀命中率为 89.69%、91.45%。两台 D 的 GPU 平均利用率为 99.99%、95.77%，调度排队均值约 63–65 毫秒。 [C40 正式结果](../runs/rsi20261205-four/native-2p2d/search-c40-s42/summary.json) · [四机遥测](../runs/rsi20261205-four/native-2p2d/telemetry)

### 原生 2P2D C60

C60 达标，平均 TTFT 为 9.46 秒，平均 TPOT 为 6.88 毫秒。输入吞吐为 203,199 tok/s，输出吞吐为 1,476.82 tok/s。C40 加压至 C60 后，输出吞吐增加约 0.58%，P90 口径交互速度由 59.21 降至 11.82 tok/s/user。对 C60 的 74 个根会话逐组留一后，平均 TTFT 的范围为 9.19–10.40 秒，跨过 10 秒门槛。 [C60 正式结果](../runs/rsi20261205-four/native-2p2d/search-c60-s42/summary.json)

C60 中 002、003 的 Prefill 平均调度排队分别为 9.90 秒和 1.90 秒，两者 GPU 平均利用率为 70.13% 和 30.07%，本地前缀命中率为 82.46% 和 89.41%。两台 Decode 的调度排队均值约 68 毫秒，单次 NIXL 传输均值约 21 毫秒。 [C60 002 Prefill](../runs/rsi20261205-four/native-2p2d/telemetry/search-c60-s42-node2-worker-28181-telemetry.json) · [C60 003 Prefill](../runs/rsi20261205-four/native-2p2d/telemetry/search-c60-s42-node3-worker-28181-telemetry.json)

### 原生 2P2D C70

C70 达标，平均 TTFT 为 9.73 秒，平均 TPOT 为 34.61 毫秒，输出吞吐为 922.25 tok/s，比 C60 低 37.55%。TPOT P50 为 7.25 毫秒，P90 为 108.55 毫秒。81 个根会话逐组留一时，平均 TTFT 为 9.42–11.21 秒。 [C70 正式结果](../runs/rsi20261205-four/native-2p2d/search-c70-s42/summary.json)

C70 的两个 Decode worker 分别有 26 次采样的运行请求数超过 20，峰值分别为 39 和 40。按 DSpark 2 的满验证批次计算，当前 60 行 CUDA Graph 捕获覆盖 20 个序列。在解码期间两台 D 的采样均高于 20 的 364 个请求中，平均 TPOT 为 98.49 毫秒。两台采样均在 20 以内的 162 个请求中，平均 TPOT 为 4.87 毫秒。其余 816 个请求属于混合区间或缺少双侧采样。该关联支持对 D 的序列上限做单项复测，并同时观察 TTFT 和 TPOT。两台 D 的 NIXL 单次均值为 85–93 毫秒，传输失败和 KV 过期计数均为零。 [Decode 采样](../runs/rsi20261205-four/native-2p2d/telemetry/search-c70-decode-queue-samples.json) · [C70 逐请求记录](../runs/rsi20261205-four/native-2p2d/search-c70-s42/aiperf_artifacts/profile_export.jsonl)

从两台 D 的 `iteration_tokens_total_bucket` 计数看，C70 有 3,061 个 engine step 超过 64 个 token，占 72,673 个 step 的 4.21%。C40、C60、C80 的这一档增量均为零。镜像源码显示该直方图统计实际计算的 prompt token 加已生成 token，CUDA Graph 分派使用调度批量，实际回退次数需用 Graph 运行模式日志确认。将 C60 和 C70 的请求按来源轨迹和轮次配对，在输入和输出 token 数均相同的 444 对请求中，平均 TPOT 仍从 7.18 升至 41.87 毫秒。 [Decode 批量计数](../runs/rsi20261205-four/native-2p2d/telemetry/decode-tokens-per-step.json) · [C60 逐请求记录](../runs/rsi20261205-four/native-2p2d/search-c60-s42/aiperf_artifacts/profile_export.jsonl) · [C70 逐请求记录](../runs/rsi20261205-four/native-2p2d/search-c70-s42/aiperf_artifacts/profile_export.jsonl)

### 原生 2P2D C71

C71 首次预热遇到 AgentX `Broken pipe`，当次未进入正式测量。代理和四台 worker 容器保持原启动时间，搜索进程以相同配置和种子自动开始第二次预热，间隔约 6 秒。第二次预热两分半时，两台 Prefill 有 43 和 31 条等待，Decode 均为空。后续点和重试在四台的运行及等待队列归零后才发放新请求，继续使用相同的预热规则。 [C71 首次预热日志](../runs/rsi20261205-four/native-2p2d/search-c71-s42/agentx.log) · [AgentX 并发搜索脚本](../benchmarks/search_agentx_concurrency.py)

第二次预热的 785 条请求全部完成。正式窗口的平均 TTFT 为 11.12 秒，平均 TPOT 为 39.62 毫秒，输出为 24.62 tok/s/GPU。1,263 条成功请求有 TTFT，另有 2 条错误记录和 54 条收尾取消的在途请求。对 83 个根会话逐组留一，平均 TTFT 为 10.71–12.88 秒。两台 Prefill 的平均排队为 7.46 秒和 8.47 秒，两台 Decode 为 0.28–0.30 秒。NIXL 交接均值为 97–102 毫秒，传输失败和过期计数均为零。 [C71 正式结果](../runs/rsi20261205-four/native-2p2d/search-c71-s42-attempt2/summary.json) · [四节点遥测](../runs/rsi20261205-four/native-2p2d/telemetry)

### 原生 2P2D C72

C72 的平均 TTFT 为 10.93 秒，平均 TPOT 为 42.22 毫秒。正式窗口导出 1,238 条成功、2 条错误记录，59 条在途请求在收尾上限到达后取消。将缺失 TTFT 设为 0 后以全部已发放请求计算，均值下界为 10.42 秒。对 84 个根会话逐组留一，均值为 10.53–12.62 秒。 [C72 正式结果](../runs/rsi20261205-four/native-2p2d/search-c72-s42/summary.json)

P 002 和 003 的平均调度排队为 9.35 秒和 6.55 秒。两台 D 为 0.30 秒和 0.33 秒，NIXL 单次均值为 103–112 毫秒，传输失败和过期计数均为零。客户端请求的 TPOT P50 和 P90 为 7.04 和 106.93 毫秒。两台 D 共 3,523 / 69,675 个执行步记录超过 64 个计算或生成 token，占 5.06%。 [四节点遥测](../runs/rsi20261205-four/native-2p2d/telemetry)

C60 与 C72 之间有 342 对同一轨迹、同一轮次的请求，输入和输出 token 数均相同。这些请求的平均 TPOT 从 6.77 毫秒升至 39.04 毫秒。与此同时，两台 D 汇总的草稿 token 接受率在 C60、C70、C72 分别为 62.34%、63.88% 和 64.39%。吞吐下滑时，草稿接受率仍处于同一范围。 [C60 逐请求记录](../runs/rsi20261205-four/native-2p2d/search-c60-s42/aiperf_artifacts/profile_export.jsonl) · [C72 逐请求记录](../runs/rsi20261205-four/native-2p2d/search-c72-s42/aiperf_artifacts/profile_export.jsonl) · [草稿计数](../runs/rsi20261205-four/native-2p2d/telemetry)

### 原生 2P2D C75

C75 平均 TTFT 为 11.71 秒，超过 10 秒门槛。P 002 和 003 的平均排队时间为 5.40 秒和 12.09 秒。两台 D GPU 平均利用率为 95.85% 和 94.18%，共有 3,045 / 74,452 个执行步超过 64 个 token，占 4.09%，接近 C70 的 4.21%。TPOT P50 为 7.58 毫秒，P90 为 103.85 毫秒。D 的 NIXL 单次均值为 88–93 毫秒，传输失败和 KV 过期计数均为零。正式窗口导出 1,381 条成功、3 条错误记录，55 个未导出的在途请求在收尾上限到达后取消。 [C75 正式结果](../runs/rsi20261205-four/native-2p2d/search-c75-s42/summary.json) · [逐节点遥测](../runs/rsi20261205-four/native-2p2d/telemetry)

C75 的排队热点移到 003，C80 的热点在 002。C75 的 002 和 003 分别处理了 1,503.62 万和 1,541.49 万未命中前缀的输入 token，正式窗口合计量相近，但 Prefill 平均执行时间为 2.00 秒和 2.80 秒，等待请求数采样峰值为 27 和 40。按当前会话哈希重建路由后，003 和 002 对应的平均 TTFT 分别为 16.25 秒和 8.18 秒。新路由对照应同时看各台排队和前缀命中，窗口总 token 均衡只反映其中一项。 [C75 002 遥测](../runs/rsi20261205-four/native-2p2d/telemetry/search-c75-s42-node2-worker-28181-telemetry.json) · [C75 003 遥测](../runs/rsi20261205-four/native-2p2d/telemetry/search-c75-s42-node3-worker-28181-telemetry.json)

将 C75 的 89 个根会话逐组留一，平均 TTFT 为 11.42–13.36 秒。以所有已发放的正式请求为分母，并给缺少 TTFT 的请求填入 0，C75 的平均 TTFT 下界仍为 11.24 秒，四副本 C238 的下界为 11.16 秒。C70 若按同一分母计算，缺失请求实际平均 TTFT 超过 16.63 秒时，整体平均会越过 10 秒。该计算反映收尾缺失记录对边界的影响，正式判定继续使用成功请求均值。 [原生 2P2D 搜索索引](../runs/rsi20261205-four/native-2p2d/search-points.json) · [四副本搜索索引](../runs/rsi20261205-four/four-tp8/search-points.json)

## 原生 2P2D 的历史优化前置核验

C20 和 C64 曾排入原生基线。C20 原定补充低负载曲线，C64 原定与四副本以相同并发对照。切换 Dynamo 时终止了原生补测，原生拐点仍待完整低负载曲线才能判定。

两台 Decode 的运行参数均为 `max-num-seqs=128` 和 `max-cudagraph-capture-size=60`。批量对照只调整 `max-num-seqs=20`，保留 DSpark 2 与 Graph 捕获档位，以相同 C70 回放测量 TPOT 尾部、D 排队、吞吐和超 64 token 执行步。确认回退机制的两组复测均可启用 `--cudagraph-metrics`，直接比较 Graph 运行模式、未填充批量和调用次数。切换后先逐一验证四条 P→D KV 路径和代理接口。 [四路径验证脚本](../quality/smoke_pd_paths.py) · [原生启动参数](../benchmarks/launch-native-1p1d.sh)

两台 Prefill 的可用主机内存约各 3.9 TiB，实验容器没有 Docker 内存上限。当前 KV 布局为 `BLHNC`。固定镜像的 `OffloadingConnector` 默认请求 `LBHNC`，启用 HiSparse 时才请求 `BLHNC`。同 TP、同头数下 NIXL 的 MLA 接收路径允许越过常规布局等同性检查，实际混合布局仍需验证。主机缓存候选只在四路径验证通过后进入正式窗口。256 GiB 初始预算按每台 Prefill 的全部 TP worker 共享计算。遥测记录 CPU KV 读写字节及次数，分别对照缓存命中和 NIXL 交接计数。 [原生启动参数](../benchmarks/launch-native-1p1d.sh) · [遥测汇总脚本](../benchmarks/report_server_window.py)

固定镜像的调度器在有多条可调度请求时应用长 Prefill 阈值，只有一条时可使用剩余批量 token 预算。开启自适应选项会把阈值提高到至少每条请求的平均预算。测试 4096 → 2048 时保持自适应关闭，并同时核对排队时间、实际 Prefill 执行时长和输入吞吐。 [原生启动参数](../benchmarks/launch-native-1p1d.sh)

## 原生 2P2D 的历史路由候选

用四副本已完成的 C224 记录离线重放 2P2D 的两路 Prefill 哈希。按各子会话自己的关联 ID 分配时，3,239 条子会话请求中有 1,551 条落到根会话以外的 P，占子会话输入 token 的 52.35%。改按根会话同路分配，P0 的请求输入 token 份额从 45.77% 变为 46.10%。这是对路由分配的计算，实际缓存命中和排队仍需上机复测。 [C224 逐请求记录](../runs/rsi20261205-four/four-tp8/search-c224-s42-attempt2/aiperf_artifacts/profile_export.jsonl) · [2P2D Prefill 哈希实现](../benchmarks/launch-native-1p1d.sh)

安装的 AgentX transport 可通过 `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` 同时传递子会话及其父会话 ID。若 2P2D 初测显示 P 阶段受限，可用这两个已有标头让子会话继承父会话的 Prefill worker，保持两端部署、输入轨迹和 Decode 调度一致，观察 P 命中率、队列和达标并发。对照与候选均发送这些标头，由路由配置决定是否使用父会话 ID。

代理支持 `PD_PREFILL_AFFINITY=session` 和 `PD_PREFILL_AFFINITY=parent`，默认使用会话哈希。父会话模式记住最近 65,536 个会话的 worker 分配，子会话优先继承已分配的父会话，父会话分配缺失时用父会话 ID 哈希。已验证嵌入代理的两代继承、重复请求、单 P 模式、流式响应以及 Decode 的原有分流。四台实验节点上的脚本均通过语法和 SHA-256 检查。路由收益以正式 2P2D 回放为准。 [启动脚本](../benchmarks/launch-native-1p1d.sh)

C80 的两个 P worker 平均等待 26.13 和 5.25 个请求，为另一个路由候选提供了依据。`PD_PREFILL_AFFINITY=parent-balanced` 把新根会话发给正在处理的 Prefill 请求较少的一台，平手时保留哈希顺序。已有会话及其子会话继续跟随原 worker。并发模拟已覆盖新根分流、父子继承、流式响应、上游请求失败和取消后的计数回收。该模式与纯父会话继承分别复测，测量排队差异和前缀复用。 [启动脚本](../benchmarks/launch-native-1p1d.sh)

用原生 2P2D 的逐请求记录估算路由分配，C80 有 53.79% 的子会话输入 token 被路由至根会话以外的 P。按根会话重新哈希后，003 的输入 token 份额从 57.05% 变为 50.92%。C40 的同一计算把 003 的份额从 51.67% 变为 36.39%，因此两档都需要观察分流和缓存的实际变化。该重放只计算路由与输入 token 分配。 [原生 C40 请求记录](../runs/rsi20261205-four/native-2p2d/search-c40-s42/aiperf_artifacts/profile_export.jsonl) · [原生 C80 请求记录](../runs/rsi20261205-four/native-2p2d/search-c80-s42/aiperf_artifacts/profile_export.jsonl)

## 原生 2P2D 的历史本机 CPU 缓存候选

若 2P2D 的 P 端因前缀复用不足出现重算和排队，可单独加本机 CPU 缓存。启动脚本用 `PREFILL_CPU_KV_GIB` 将 Prefill 的 NIXL producer 与 vLLM 内置 `OffloadingConnector` 组合，Decode 继续使用 NIXL consumer。候选首档为每台 P 256 GiB。正式基线使用 NIXL producer，未配置该选项。 [启动脚本](../benchmarks/launch-native-1p1d.sh)

固定镜像已通过 256 GiB 参数解析和混合缓存管理器兼容声明检查。组合连接器在 P 端请求 `LBHNC` 布局。试跑需实测四条 P→D 路径、长上下文、缓存命中以及 CPU 回读，再以同档 AgentX 并发比较排队和延迟。

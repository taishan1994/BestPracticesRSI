# 两机 AgentX C20 实验协议

本协议用于复跑。实际配方与测量见 [拓扑对比](../reports/topology-comparison.md) 和 [1P1D 调优](../reports/optimization-results.md)。

## 时间与资源

- 2026-12-03 22:00（Asia/Shanghai）之后复查交付节点。实验最迟 2026-12-04 07:00 归还。
- 复查 GPU 进程及显存、现有容器和入口摘流状态。仅在确认释放的两台节点上占用 GPU。
- 实验 API 使用 28180（统一入口）、28181/28182（独立副本）。控制平面及 NIXL 另用空闲实验端口，避开线上 19180、19181、18080。
- 进程和容器使用当前实验独占的名称及标签。启动前记录原有容器和 GPU 进程；为两机实验资源设置独立的截止清理，归还时确认容器退出和 GPU 显存恢复至开跑前。线上容器和其他作业由各自维护者管理。
- 两台确认分配后，在每台主机从保留在原位的脚本路径运行 `bash lease-cleanup.sh arm LEASE_ID` 并检查定时器已生效。将打印的两个标签传给所有实验容器（含 Compose 服务及容器内压测任务）。定时器在归还前 5 分钟停止带这两个标签的运行容器。实验提前结束时调用 `bash lease-cleanup.sh release LEASE_ID` 即刻释放，并保存两端 GPU 进程和显存复查。AgentX 客户端脚本另有截止超时。
- 保留硬件验收、配方、环境身份、压测原始产物、错误与清理证据。22:00 复查未通过时，继续保留实验待执行的状态。
- 分配确认后执行 [两节点硬件验收](../hardware/acceptance-runbook.md)，包含 16 rank NCCL 与双向 RDMA。以实际测出的网卡和路径配置 E02/E03。

## 三组部署

| ID | 拓扑 | 实施和证据 |
| --- | --- | --- |
| E01 | 两台各一个聚合 TP8 实例，统一入口分流 | 从指定 KSEO 目录冻结运行配置。部署两套隔离实例，记录入口路由及两台各自的完成请求计数。保留会话归属策略。 |
| E02 | 两台合成一个跨机模型实例 | 优先两机 TP16，检查模型分片和跨机通信支持。若须改用 TP8×PP2，登记实际拓扑与变更原因，按该身份做比较。验证两个节点确实参与同一实例。 |
| E03 | 两台 1P1D，各 8 卡 | 参考项目 Dynamo 4P5D 的逐角色配方，缩为一个 P 和一个 D，保持源版本记录。按实测网卡迁移 EFA 设定，验证 KV 路径及交接错误计数。 |

先准备主模型、草稿和 tokenizer 版本、服务镜像 digest、实际 argv/env、物理 GPU UUID 和 RDMA 映射。三组使用同样的主模型、tokenizer、业务模板、真实投机验证与二机资源预算。保留三种部署所需的各角色设置。源配方不可统一的差异逐项登记，解释时按整套服务方案比较，避免把差异全归因到拓扑。

在两端实际只读挂载路径上使用已核验的 KSEO 模型清单，或运行 `deploy.sh freeze-model` 生成主模型和草稿的完整清单。用 `python benchmarks/check-model-pair.py --a-model A_MODEL --b-model B_MODEL --a-draft A_DRAFT --b-draft B_DRAFT` 复核两机清单及本地客户端 tokenizer。若 tokenizer 版本与原始服务文件不一致，先取得同版文件并重新核验。该脚本对照清单中的摘要，原结论还需启动时核对每个容器实际挂载的是已验收目录。

E01 在首台以实验专用容器运行 [replica_proxy.py](replica_proxy.py)，其 28180 端口绑定私网。设置 `REPLICA_A_IP`、`REPLICA_B_IP` 和 `VLLM_API_KEY`，将 `benchmarks/` 只读挂载到容器。代理直接转发流式响应，按 AgentX 的 `X-Correlation-ID` 将同一会话路由到同一个后端，并记录各后端的请求数与状态码。基准前先分别检查 28181、28182 的模型和流式响应，再确认相同会话的请求始终到同一后端。错误请求保留在 AgentX 记录中。

E01 两机各从指定目录的 KSEO 代码与 Dynamo/vLLM 配置生成新部署包，核对镜像 ID、权重、内存预约和 KSEO preflight。使用 [render-kseo-replica.py](render-kseo-replica.py) 将每台的新包生成独立 Compose，保留 TP8、本地 Mooncake 池和 Dynamo 前端，并将两个前端分别映射到私网 28181、28182。生成器校验原包摘要，只接受实验目录内的读写挂载和模型的只读挂载。部署前启用归还定时器，并核对 GPU、端口和内存。用 `python render-kseo-replica.py RUN --bind NODE_A --port 28181 --lease LEASE_ID > RUN/e01.json` 生成 Compose 后，执行 `docker compose -f RUN/e01.json config --quiet` 核验。运行前确认所有服务的镜像已就绪且具有两个租约标签。比较时将 `stream-interval` 设为 1，并使用 DSpark 的 block 验证。 [固定版本 KSEO Dynamo 配方](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/kimi-b300-4tb-dynamo-vllm.json)

E01 启动时，现场镜像的参数解析器拒绝原配置的 `--mamba-cache-mode all`，Dynamo worker 也拒绝 `--disable-uvicorn-access-log`。主模型加载完成后，镜像报告 DSpark 草稿的滑动窗口注意力与原配置指定的 `TOKENSPEED_MLA` 不兼容。实验配置改用 `align`，移除 Uvicorn 参数，并让 vLLM 自动为草稿选后端。DSpark 保持四个草稿 token。各次启动日志均保留，三组比较涵盖各自的引擎、缓存及路由配置。

E02 使用 [launch-two-node-instance.sh](launch-two-node-instance.sh) 在两台节点分别以 rank 0、rank 1 启动，默认 TP16/DCP8，API 仅由 rank 0 提供。按已验收的控制网和 RDMA 设备设置 `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA` 等参数。使用固定镜像先核对 `vllm serve --help`、模型及草稿身份，随后用启动日志和 NCCL 证据确认 16 rank、跨机 RDMA 及两个节点的资源参与。TP8×PP2 是显式备选 `PARALLEL_LAYOUT=tp8pp2`，需单独记录实际可用性。 [vLLM 多节点 multiprocessing 指南](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)

E03 的[原生 vLLM 实现](launch-native-1p1d.sh)取 InferenceX #5068 的 4P5D/c660 引擎参数。两端分别执行 `prefill` 与 `decode`，P 机另起 `proxy`，共用 `LEASE_ID`、P/D 私网地址和实验 API key。固定端口 28180/28181/28182 与 NIXL 28202；Dynamo、EFA、Mooncake Store 的专有配置由原生接口和 NIXL/UCX 替代。两端的运行时镜像及主模型、草稿使用经过验收的相同身份。启用 P/D worker 前选定 `UCX_NET_DEVICES`，冒烟须确认 KV 元数据从 P 交给 D，并用引擎和网络证据确认传输路径。对比默认用 `stream-interval=1`，与原配方 10 的差异要保留。调优入口包括 `LONG_PREFILL_THRESHOLD`、`DSPARK_NUM_TOKENS`（两端相同）、每端的 `MAX_NUM_SEQS`、`MAX_BATCH_TOKENS` 和 UCX 映射。 [InferenceX #5068 原始配置](https://github.com/SemiAnalysisAI/InferenceX/pull/5068/files)

## AgentX 压测

- [InferenceX Standalone AgentX 指南](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/agentx-standalone.md)。固定 `agentx-harness==1.0.14`、`agentx` 场景、`semianalysis_cc_traces_weka_062126` 数据集、并发 20、种子 42。冻结数据集 resolved revision、缓存位置和 profile 解析后配置。
- 公开语料固定到 [Hub revision 23f152f](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729)。安装 harness 后，执行 `python benchmarks/prepare-agentx-corpus.py NEW_HUB_CACHE --datasets-cache NEW_DATASETS_CACHE` 下载并校验 1,847,151,435 字节的 `traces.jsonl`，构建 Arrow 缓存，并用 AgentX 实际调用的公开语料加载方式复核离线可读取 393 条轨迹。正式压测使用这两个缓存路径，并设置 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`，使用本地 tokenizer。复制缓存到另一主机后重复离线探测，避免到压测时才发现运行环境不能解析缓存。
- 初始正式测量 1200 秒，同样的预热/缓存初态与自然排空。同场景的短时冒烟只用于验证入口、流式回复和 GPU 分配，不纳入对比。
- 在隔离客户端环境安装固定 harness，使用 `bash benchmarks/run-agentx-c20.sh http://HOST:28180 TOKENIZER_DIR NEW_RESULT_DIR`。保存客户端逐请求原件、汇总、GPU/引擎指标和版本来源。
- 已准备本地 Linux x86_64 / CPython 3.12 wheelhouse，传到压测客户端后先在该目录执行 `sha256sum -c SHA256SUMS`，再用隔离 venv 执行 `python -m pip install --no-index --find-links WHEELHOUSE agentx-harness==1.0.14`。按 [client-preflight.json](client-preflight.json) 核对归档与语料，并保存客户端的位置、CPU 资源与版本；三个拓扑复用同一压测客户端，避免跨公网链路变动污染延迟比较。
- 离线客户端归档传输前后核对包的 SHA-256，解压到本次实验的空目录。启动前须确认 wheelhouse 校验通过、实际客户端是 x86_64/CPython 3.12，并从解包的 `hf` 和 `datasets` 运行一次离线核验。归档中的 tokenizer 只有在与服务端文件摘要一致时才能使用，否则使用服务端的同版 tokenizer。AgentX 缓存和安装工作放在 GPU 预热前，压测时三组复用同样的客户端和 CPU 配额。
- 报告成功/失败/超时、输出 tokens/s、请求/s、按 GPU 归一化吞吐及 TTFT、TPOT、ITL 的 P50/P90/P95/P99。AgentX 固定窗吞吐与包含排空的框架 goodput 分开。SSE 合并 token 时区分块间隔和逐 token ITL。SLA 和质量门槛在候选筛选前冻结。
- 每个正式 profile 运行 `python benchmarks/report_agentx.py PATH/profile_export_aiperf.json --gpus 16`，保存 JSON 输出。冻结 SLA 后追加 `--ttft-limit-ms` 和 `--tpot-limit-ms`，计算包含排空的 goodput。脚本保留两份原始输入的 SHA-256，分别报告逐请求 TPOT 及 AIPerf 导出的逐请求平均 ITL。实际质量门禁和固定窗结果仍以原始产物及其验证为准。

## OptimizationRSI

锁定通过验收的 E03。先依据实测瓶颈任选一个因素筛选，例如 P 长提示分块阈值、D 调度容量、DSpark 草稿数或 RDMA 映射。每轮固定 20 并发并保留配对 seed。筛选通过后，按框架至少三组独立配对、交替顺序确认，保留基线、候选和门禁数据。未完成确认的指标只报观测，不标为已确认收益，并保留回滚配方。

对需要重启的 E03 轮次可分别设置 P、D 的 `COMPILE_CACHE_DIR`，在同一角色和镜像下复用磁盘编译缓存。GPU KV 缓存随每次模型服务重启清空。正式指标从统一预热后的 AgentX 计时窗口计算，启动和编译时间单独记录。

三组对照和优化确认按 GPU 归还时间倒排。时间不足时归档真实结果和未完成项。框架轮次由 dashboard 记录，原始样本和运行契约在结果目录追溯。

# 两机 AgentX C20 实验协议

状态：待节点释放、硬件验收与环境冻结。此文件记录测试计划，不含本地吞吐或时延结果。

## 时间与资源

- 2026-12-03 22:00（Asia/Shanghai）之后复查交付节点。实验最迟 2026-12-04 07:00 归还。
- 复查 GPU 进程及显存、现有容器和入口摘流状态。仅在确认释放的两台节点上占用 GPU。
- 实验 API 使用 28180（统一入口）、28181/28182（独立副本）。控制平面及 NIXL 另用空闲实验端口，避开线上 19180、19181、18080。
- 进程和容器使用当前实验独占的名称及标签。启动前记录原有容器和 GPU 进程；为两机实验资源设置独立的截止清理，归还时确认容器退出和 GPU 显存恢复至开跑前。线上容器和其他作业由各自维护者管理。
- 两台确认分配后，在每台主机从保留在原位的脚本路径运行 `bash lease-cleanup.sh arm LEASE_ID` 并检查定时器已生效。将打印的两个标签传给所有实验容器（含 Compose 服务及容器内压测任务）。定时器在归还前 5 分钟停止带这两个标签的运行容器。实验提前结束时调用 `bash lease-cleanup.sh release LEASE_ID` 即刻释放，并保存两端 GPU 进程和显存复查。AgentX 客户端脚本另有截止超时。
- 保留硬件验收、配方、环境身份、压测原始产物、错误与清理证据。22:00 复查未通过时，继续保留实验待执行的状态。

## 三组部署

| ID | 拓扑 | 实施和证据 |
| --- | --- | --- |
| E01 | 两台各一个聚合 TP8 实例，统一入口分流 | 从指定 KSEO 目录冻结运行配置。部署两套隔离实例，记录入口路由及两台各自的完成请求计数。保留会话归属策略。 |
| E02 | 两台合成一个跨机模型实例 | 优先两机 TP16，检查模型分片和跨机通信支持。若须改用 TP8×PP2，登记实际拓扑与变更原因，按该身份做比较。验证两个节点确实参与同一实例。 |
| E03 | 两台 1P1D，各 8 卡 | 参考项目 Dynamo 4P5D 的逐角色配方，缩为一个 P 和一个 D，保持源版本记录。按实测网卡迁移 EFA 设定，验证 KV 路径及交接错误计数。 |

先准备主模型、草稿和 tokenizer 版本、服务镜像 digest、实际 argv/env、物理 GPU UUID 和 RDMA 映射。三组使用同样的主模型、tokenizer、业务模板、真实投机验证与二机资源预算。保留三种部署所需的各角色设置。源配方不可统一的差异逐项登记，解释时按整套服务方案比较，避免把差异全归因到拓扑。

E01 入口从 `python benchmarks/render_replica_ingress.py --bind NODE_A --replica-a NODE_A --replica-b NODE_B > nginx.conf` 渲染，NODE_A/B 均使用已分配主机的内网 IP。先分别检查 28181/28182 上的模型和流式响应，再用实验独占的有标签容器以 host 网络加载此配置到 28180。代理不合并流式响应；按 AgentX 的 `X-Correlation-ID` 固定一个会话的后端，保留每个后端的请求数与状态码。错误请求保留在 AgentX 记录中。基准前用两组不同相关 ID 确认两个后端均可达，另在日志确认同一 ID 的连续请求命中同一后端。启动容器前先用当前 NGINX 运行时执行 `nginx -t -c /etc/nginx/nginx.conf`。

E02 使用 [launch-two-node-instance.sh](launch-two-node-instance.sh) 在两台节点分别以 rank 0、rank 1 启动，默认 TP16/DCP8，API 仅由 rank 0 提供。按已验收的控制网和 RDMA 设备设置 `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA` 等参数。使用固定镜像先核对 `vllm serve --help`、模型及草稿身份，随后用启动日志和 NCCL 证据确认 16 rank、跨机 RDMA 及两个节点的资源参与。TP8×PP2 是显式备选 `PARALLEL_LAYOUT=tp8pp2`，需单独记录实际可用性。 [vLLM 多节点 multiprocessing 指南](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)

## AgentX 压测

- [InferenceX Standalone AgentX 指南](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/agentx-standalone.md)。固定 `agentx-harness==1.0.14`、`agentx` 场景、`semianalysis_cc_traces_weka_062126` 数据集、并发 20、种子 42。冻结数据集 resolved revision、缓存位置和 profile 解析后配置。
- 初始正式测量 1200 秒，同样的预热/缓存初态与自然排空。同场景的短时冒烟只用于验证入口、流式回复和 GPU 分配，不纳入对比。
- 在隔离客户端环境安装固定 harness，使用 `bash benchmarks/run-agentx-c20.sh http://HOST:28180 TOKENIZER_DIR NEW_RESULT_DIR`。保存客户端逐请求原件、汇总、GPU/引擎指标和版本来源。
- 报告成功/失败/超时、输出 tokens/s、请求/s、按 GPU 归一化吞吐及 TTFT、TPOT、ITL 的 P50/P90/P95/P99。AgentX 固定窗吞吐与包含排空的框架 goodput 分开。SSE 合并 token 时区分块间隔和逐 token ITL。SLA 和质量门槛在候选筛选前冻结。
- 每个正式 profile 运行 `python benchmarks/report_agentx.py PATH/profile_export_aiperf.json --gpus 16`，保存 JSON 输出。冻结 SLA 后追加 `--ttft-limit-ms` 和 `--tpot-limit-ms`，计算包含排空的 goodput。脚本保留两份原始输入的 SHA-256，分别报告逐请求 TPOT 及 AIPerf 导出的逐请求平均 ITL。实际质量门禁和固定窗结果仍以原始产物及其验证为准。

## OptimizationRSI

锁定通过验收的 E03。先依据实测瓶颈任选一个因素筛选，例如 P 长提示分块阈值、D 调度容量、DSpark 草稿数或 RDMA 映射。每轮固定 20 并发并保留配对 seed。筛选通过后，按框架至少三组独立配对、交替顺序确认，保留基线、候选和门禁数据。未完成确认的指标只报观测，不标为已确认收益，并保留回滚配方。

三组对照和优化确认按 GPU 归还时间倒排。时间不足时归档真实结果和未完成项。框架轮次由 dashboard 记录，原始样本和运行契约在结果目录追溯。

# KSEO 单机聚合部署与测试基线

用于后续 B300 / Kimi-K3.1-Pro 的 PD 分离对比。对照对象为一台八卡 B300 上由同一聚合 worker 完成 Prefill 和 Decode 的服务，客户端经原生 Dynamo Frontend 访问，Mooncake 提供 CPU KV 池。

## 1. 来源和当前证据

仓库为 `justzhanghong/KSEO` 的 `day0_deploy` 分支。此次解析到的固定 commit 为 `5166e503dc924d8cdb69261d6684030a0c238d4e`，读取日期为 2026-12-03。以下总结以该 commit 的单机示例为依据。上游说明当前是配置和 CPU 检查准备阶段，Kimi 真实服务、缓存恢复和完整业务测试仍待 GPU 验收。本项目尚未获得该方案的本地测量结果。 [固定版本单机说明](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/README.md)

| 内容 | 固定版本入口 |
| --- | --- |
| 单机部署控制器 | [deploy.sh](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/deploy.sh)，其入口转交 `manage.py` |
| Dynamo 单机配置 | [kimi-b300-4tb-dynamo-vllm.json](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/kimi-b300-4tb-dynamo-vllm.json) |
| 原生 vLLM 对照 | [kimi-b300-4tb-vllm.json](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/kimi-b300-4tb-vllm.json) |
| 镜像与复用检查 | [Dockerfile](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/Dockerfile)、[check_reuse.py](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/examples/single-node-kv/check_reuse.py) |
| 业务与缓存测试 | [缓存速度合同](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/docs/day0-standard-cache-speed.md) |
| 最终性能曲线 | [TPGS–Interactivity 协议](https://github.com/justzhanghong/KSEO/blob/5166e503dc924d8cdb69261d6684030a0c238d4e/docs/tpgs-final-curve.md) |

## 2. 单机如何部署

```mermaid
flowchart LR
    A["测试客户端"] --> B["Dynamo Frontend<br/>19180 · kv 路由"]
    B --> C["聚合 vLLM worker<br/>8×B300 · Prefill + Decode"]
    C <--> D["Mooncake Store<br/>独立 CPU provider + Master"]
    E["etcd / NATS"] -.-> B
    E -.-> C
```

Dynamo 提供原生入口、服务发现及 GPU KV 事件路由，vLLM 执行模型并读写 Mooncake。Master 管理元数据，独立 provider 持有 CPU 内存，worker 退出后池可继续存活。

单机 Kimi 配置为 A/B **串行**切换，两者使用同一组 GPU 0–7。正常测试只有一个 TP8 worker 活跃。A 停止后由全新 B 验证池中 KV 的恢复。并行小模型示例可用于独立路由检查，Kimi 单 worker 的结果只能证明该范围内的入口与复用行为。

Dynamo 模式客户端推理访问 19180，worker 的 19181 用作系统/指标端口。原生 vLLM 对照直接访问其 19181 推理入口。Dynamo 的 `kv` 路由在该版本关注 worker GPU KV 与负载，CPU 池查找由 worker/connector 执行。

### 硬件和内存候选

上游记录的用户报告规格为 2×Intel 6767P、4TB RAM、8×B300、4×7.68T NVMe、8×800Gbps CX8，RoCEv2。实际显存、NUMA、互联、RAM 可用量和网络映射待验收。

CPU 池设为整池 2048GiB，每个 GPU requester 缓冲为 1GiB，host 预留 768GiB。单 worker 候选预算为 `2048 + 8×1 + 768 = 2824GiB`，还需核对权重加载、pinned memory 与进程峰值。各 rank 的 `global_segment_size=0`，池只由 provider 分配一次。当前脚本走 TCP 和隔离 Docker bridge，KV offload 使用 CPU 层。

### 运行时与引擎配置

| 项目 | Dynamo 单机候选 |
| --- | --- |
| base 镜像 | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0-kimi-k3.1-pro-dev.1` |
| 构建层 | 固定安装 `mooncake-transfer-engine==0.3.14`，使用 `--no-deps` |
| Dynamo 来源 | `229be5cff1156859b0e3e43b598ee800b2f81ccc` 对应的官方示例 |
| 模型 | `moonshotai/Kimi-K3.1-Pro`，主模型 revision 和文件清单启动前填写 |
| 原生上下文候选 | 1048576，预检需与实际模型配置相符 |
| 并行 | TP8 / DCP8 / EP8，DCP A2A、interleave=1 |
| 调度 | `max_num_seqs=64`、批 token 上限 16384、Prefill 调度间隔 8 |
| 内存与 KV | GPU 占比 0.97、FP8 KV、indexer MXFP4、Mamba cache FP32 |
| MoE 与 Decode | `deep_gemm_mega_moe`、`decode_backend=latency_specialized` |
| 图与内核 | 关闭 eager，`FULL_DECODE_ONLY`，capture sizes 为 5 至 320、步长 5；`use-replayssm` |
| 投机 | DSpark 4 tokens、probabilistic draft、真实 standard rejection |
| 草稿模型 | `Inferact/Kimi-K3.1-Pro-DSpark`，revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| API | 保留多模态，使用 `kimi_k3` 工具/推理解析，Frontend decoding |
| 生成候选 | temperature=1.0、top_p=0.95，沿用原生默认思考档位并实测确认 |
| 流式 | `stream-interval=10`，客户端 chunk 间隔须单独记录 |

完整参数与环境变量以固定版本 JSON 和实际生成命令为准。镜像 tag 在构建时解析 digest，运行时再记录 Image ID、vLLM/Dynamo/Mooncake 包版本及 connector 摘要。上述组合属于待验候选，兼容性变更形成新配方身份。

参数最初参考 InferenceX 单机 C64 配方，但上游服务候选更换了镜像组合、草稿、采样策略与 KV offload。历史公开配方含 synthetic acceptance；当前服务采用真实采样，因此性能要重新测量。C64 是参考并发，`max_num_seqs=64` 是 worker 调度上限，业务入口 C261/351 是另一层的在途负载。

原生 vLLM 对照使用不同 base digest，按上游配置另建包并保存实际版本。它可帮助观察路径差异。要单独归因 Dynamo 开销，需进一步构造相同运行时、引擎和缓存配置的成对实验。

### 启动顺序

以下为上游 Linux 示例的整理，命令在固定版本 KSEO 工作目录下执行。先准备本任务路径，主模型和草稿权重分别冻结完整文件清单。将配置复制到任务目录，填写模型路径、revision、清单和验收后的资源预算。

```bash
# TASK_ROOT、MODEL_DIR、DRAFT_MODEL_DIR 均为当前任务的绝对路径
EXAMPLE=examples/single-node-kv
bash "$EXAMPLE/deploy.sh" freeze-model --model-dir "$MODEL_DIR" \
  --out "$TASK_ROOT/contracts/model-files.json"
bash "$EXAMPLE/deploy.sh" freeze-model --model-dir "$DRAFT_MODEL_DIR" \
  --out "$TASK_ROOT/contracts/draft-model-files.json"

bash "$EXAMPLE/deploy.sh" build-image --task-root "$TASK_ROOT"
# Dynamo 模式另准备 etcd:3.6.1 与 nats:2.11.4，并记录镜像身份
docker pull bitnamilegacy/etcd:3.6.1
docker pull nats:2.11.4

bash "$EXAMPLE/deploy.sh" prepare \
  --config "$TASK_ROOT/contracts/kimi-single-node.json" --task-root "$TASK_ROOT"
# RUN 取上一命令实际生成的 single-node-kv/日期_秒_UUID 目录
bash "$RUN/assets/deploy.sh" preflight --run-dir "$RUN"
bash "$RUN/assets/deploy.sh" start-pool --run-dir "$RUN"
bash "$RUN/assets/deploy.sh" start-instance --run-dir "$RUN" --instance a
bash "$RUN/assets/deploy.sh" status --run-dir "$RUN"
```

`prepare` 生成冻结配置、Compose、实例目录与 manifest。`preflight` 核对模型、RAM、镜像、connector、路由 CLI 和事件桥接。`start-pool` 启动池、控制面与 Frontend，随后启动聚合 worker。健康检查后，继续实际推理和完整 API 验收。

## 3. 单机如何测试

### 第一层，API 与缓存复用

通过实际 Frontend 检查推理、流式、工具、图文、usage 和原生 metrics。完整 Day0 还要求真实 Claude Code 的文本、图文、工具、缓存和流式五类任务。测试保持模型、模板、思考和输出预算一致，保留 SSE 原件。

跨实例复用由下列入口执行。该诊断会实际发请求并停止 A、启动 B，池与 Frontend 持续运行。

```bash
python3 "$RUN/assets/check_reuse.py" --run-dir "$RUN" \
  --a a --b b --expected-regex KSEO_KV_OK --max-tokens 768
```

A 先预热 3 个互异长 nonce 前缀，等待写入，再停 A、起新 B。B 发送 3 个不同前缀阴性请求及 3 个原前缀请求。验收同时要求池容器身份和重启次数连续、阴性缓存读为零、共享前缀缓存读大于零，以及 B 的 Store `load_get` 字节增加。保存输出正确性、usage、SSE 和时延证据，区分命中恢复与回退重算。该检查回答进程更换后能否恢复 KV。

### 第二层，固定业务 shape 的六档速度

| 完整输入 / 实际输出 | Frontend 总并发 | 实际缓存读目标 | 每档正式样本 |
| --- | ---: | --- | ---: |
| 100000 / 768 | 261 | 0%、80%、95%，各自独立 | 783 |
| 100000 / 768 | 351 | 0%、80%、95%，各自独立 | 1053 |

每档前排空并清空 GPU、CPU 和共享池，保存清空证据。0% 档核对实际 usage 为零，含共同模板前缀影响。80%/95% 档按 tokenizer 和 block 粒度构造前缀并预热，预热单独计时。正式样本量为 3×入口并发，失败样本保留。实际缓存比例由原生 usage 复核，按 token 总量加权汇总。

上游的 C261/351 是业务验收目标，单机是否能承受这些入口负载需测量。记录客户端在途、worker running、等待队列及实际样本数，若未达到目标则报告实际覆盖。流式 interval 合并 token 后，ITL 需要真实 token 时序支撑。

### 第三层，持续负载和稳定性

- 标准 shape 100000/768、总 C261，至少 900 秒稳态。
- 总 C351，按冻结的真实轨迹执行三小时回放或完成全部轨迹，并自然排空。
- 1200 个互异样本稳定性，单独记录分母、错误、超时和资源异常。
- 输入分桶、并发阶梯、上下文/图片/取消等边界及能力回归。

这些属于不同测试合同，保存各自数据身份、计时和覆盖。数据集与轨迹来自外部任务配置，后续比较前冻结可用数据及 tokenizer 结果。原文业务合同中部分 C261 冷缓存时延阈值仅作参考，逐档记录门槛适用性。该政策与本项目发布门禁分别评估。

### 第四层，最终 TPGS–Interactivity 曲线

上游 Best 最终曲线协议对每个并发运行一轮 1200 秒，以预先冻结的大步长粗扫，再细化到步长 4。每点全层冷启动，点内自然缓存复用如实记录。发流窗口结束后自然排空，逐请求保留完整时序。

| 指标 | 上游定义 |
| --- | --- |
| 曲线横轴 | 逐请求 `E2E / 实际输出 token` 的 P90 取倒数 |
| 总 TPGS | 窗口内完成请求的输入与输出 token 总量 / 实际 GPU 数 / 1200 秒 |
| 另报 | 输出吞吐、output TPGS、命中率、窗口内/迟完成/错误数量 |
| 该曲线 SLO | P90 TTFT ≤10 秒且 P90 TPOT ≤50 毫秒 |
| 迟完成请求 | 延迟进入曲线/SLO，token 不进入固定窗口吞吐 |

上游曲线按原协议记录。本项目确认收益仍按 [framework.md](../../../framework.md) 的独立配对测量和有效输出吞吐评估，重复次数与统计方法在比较前冻结。两种窗口和分母分别计算。

## 4. 后续 PD 分离如何与单机方案比较

以下是本项目的比较设计。先在本地跑出合格单机基线，再执行 PD 候选。

| 比较组 | 对照资源 | 回答的问题 |
| --- | --- | --- |
| 单机能力基线 | 1 台、8 卡聚合服务 | 单机实际支持的负载、吞吐、时延、缓存与质量 |
| 同资源对照 | N 台聚合副本 vs N 台总资源的 PD 部署 | 相同资源预算下，分离带来多少端到端收益 |
| 同目标容量对照 | 两方案各自达到同 SLA 所需资源 | 达到业务容量的成本、资源利用和扩展效率 |

PD 使用更多节点时，同时报告总吞吐、单卡吞吐和资源数。同资源聚合组需要重新测量多个实际副本的服务整体。多副本路由也记录实际请求分布和总队列。

必须冻结模型与草稿文件、运行时和 connector、实际采样与思考设置、上下文/输出、请求集合、seed、到达率或并发、流式设置和质量规则。CPU 池总量、每卡缓冲、缓存重置及预热协议保持可比。若单机为 TCP、PD 为 RoCE，或运行时升级，报告对应变更，必要时增加消融。

PD 组额外测 P/D 排队、KV handoff、转换与重分片、网络流量和瞬时双份 KV 容量。两组通过同一业务入口层测客户端时延，并监控全部计算节点。所有投入的 P/D GPU 都进入资源分母。

建议先用单机已覆盖的并发档建立成对比较，再跑业务 C261/351 和容量边界。固定缓存速度、冷启动曲线与真实轨迹分别比较。质量、错误、恢复和长上下文也使用同一套验收样例。

### 待填结果表

| 指标 | 单机聚合，8 GPU | N 台聚合，同资源 | PD 候选，同资源 |
| --- | --- | --- | --- |
| 配方/部署 ID、镜像/模型身份 | 待测 | 待测 | 待测 |
| 节点/GPU、CPU KV 池、网络 | 待冻结 | 待冻结 | 待冻结 |
| 负载、并发、实际缓存率 | 待测 | 待测 | 待测 |
| TTFT / TPOT Mean、P90、P95、P99 | 待测 | 待测 | 待测 |
| 成功率 / SLA 达标率 | 待测 | 待测 | 待测 |
| 输出吞吐 / 有效输出吞吐 | 待测 | 待测 | 待测 |
| 总 TPGS / output TPGS | 待测 | 待测 | 待测 |
| 峰值显存/RAM、恢复和质量结论 | 待测 | 待测 | 待测 |
| 原始记录、计时协议和统计版本 | 待测 | 待测 | 待测 |

结果存入本项目的 `runs/` 和 `reports/`，引用本说明及固定上游 commit。确认合格后才锁定 `baseline_id`。归档保留部署配置、原始指标、质量与恢复证据，再按项目规则清理临时产物。

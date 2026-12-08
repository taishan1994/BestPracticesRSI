# Kimi-K3.1-Pro Dynamo 2P2D 多模态部署手册

## 实测配置与并发

本文记录 2026-12-06 至 2026-12-07 在四台八卡 L20D 上实测的 Dynamo 2P2D。配置取自 InferenceX B300 4P5D 的 C640 配方，部署为两个 Prefill 和两个 Decode，使用 RoCE/UCX 进行跨机 KV 交接。C240 是原文本曲线的吞吐与交互拐点。种子 42 下，原文本 C373 达标、C374 超标。 [InferenceX C640 参考结果和配方](https://github.com/SemiAnalysisAI/InferenceX/pull/5175)

| 配置与负载 | 并发 | 输入 tok/s | 输出 tok/s | 输出 tok/s/GPU | TTFT 平均 / P90（s） | TPOT 平均 / P90（ms） | ITL 平均 / P90（ms） | QPS | E2E 平均 / P90（s） | P 端前缀命中 | SLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 纯文本配置 · AgentX 文本 | C240 | 878,829 | 6,751.62 | 210.99 | 2.17 / 4.06 | 14.98 / 18.69 | 14.98 / 18.69 | 7.76 | 15.28 / 33.30 | 94.95% | 达标 |
| 多模态配置 · AgentX 文本 | C240 | 877,650 | 6,719.09 | 209.97 | 2.25 / 4.44 | 14.86 / 18.49 | 14.86 / 18.49 | 7.76 | 15.23 / 33.03 | 94.96% | 达标 |
| 多模态配置 · AIPerf 图文 | C240 | 182,200 | 9,310.04 | 290.94 | 1.46 / 1.81 | 14.46 / 14.80 | 14.46 / 14.80 | 72.73 | 3.29 / 3.66 | 84.35% | 达标 |
| 纯文本配置 · AgentX 文本 | C373 | 976,146 | 7,517.99 | 234.94 | 9.80 / 16.61 | 18.53 / 21.55 | 18.53 / 21.55 | 8.66 | 25.81 / 47.85 | 94.72% | 达标 |
| 多模态配置 · AgentX 文本 | C373 | 966,247 | 7,419.17 | 231.85 | 10.67 / 18.30 | 18.20 / 21.36 | 18.20 / 21.36 | 8.56 | 26.39 / 48.84 | 94.74% | 超标 |
| 多模态配置 · AIPerf 图文 | C373 | 181,729 | 9,285.92 | 290.18 | 3.29 / 3.68 | 14.44 / 14.75 | 14.44 / 14.75 | 72.55 | 5.13 / 5.52 | 84.35% | 达标 |

- **AgentX 文本**使用 1.0.14，393 条轨迹，种子 42，每路追加 10 条预热请求，正式窗口 900 秒。两组文本复测沿用同一数据集与 DSpark 合成接受设置。
- **AIPerf 图文**使用 1.0.14，种子 42，每条请求包含目标 2,048 token 的合成文本和一张 512×512 JPEG，生成上限 128 token，60 秒预热，900 秒正式窗口。图文和文本使用各自的请求内容，共用 C240 和 C373 两个并发档位。
- **SLA** 为平均 TTFT ≤ 10 秒且平均 TPOT ≤ 50 毫秒。前缀命中率按两台 Prefill 的本地和共享命中 token 之和除以查询 token 数。

开启多模态后，C240 文本每卡输出变化 **−0.48%**，平均 TTFT 变化 **+3.65%**。C373 文本每卡输出变化 **−1.31%**，平均 TTFT 变化 **+8.84%**，超过 10 秒门槛。两档文本分别在收尾时取消 37 和 69 条在途请求。

正式图文 C240、C373 分别成功 65,669 和 65,631 条，平均输入包含图像 token 后为 2505 和 2505 token，平均输出为 128 和 128 token。两档接口错误数均为零。图文并发从 C240 提高到 C373 后，平均 TTFT 约为原来的 2.26 倍，QPS 下降 0.26%。

原文本基线的 C320 平均 TTFT 为 5.39 秒，P90 为 11.01 秒，平均 TPOT 为 18.61 毫秒，输入和输出分别为 962,195 和 7,349.48 tok/s，每卡输出 229.67 tok/s。C374 相邻超标点平均 TTFT 为 10.012 秒，平均 TPOT 为 18.46 毫秒，输入和输出分别为 980,148 和 7,554.52 tok/s，每卡输出 236.08 tok/s。AgentX 端到端归一化 P90 的交互速度在 C240、C320、C373 和 C374 分别为 28.75、12.91、8.22 和 8.03 tok/s/user。

## 节点与 KV 路径

| 节点 | 内网地址 | 角色 | 实验端口 |
| --- | --- | --- | --- |
| 003 | `192.0.2.13` | Prefill、Dynamo Frontend、etcd、NATS、Mooncake master | Prefill 28181。Frontend 28180 绑定回环。etcd 28379，NATS 28422，Mooncake 28511 |
| 002 | `192.0.2.12` | Prefill | 28181 |
| 004 | `192.0.2.14` | Decode | 28182 |
| 005 | `192.0.2.15` | Decode | 28182 |

每个 worker 使用本机八张 GPU。四台共用 Mooncake master，32 个 rank 各注册 190 GiB，池总容量 **5.94 TiB**。每次请求的 Prefill → Decode KV 交接由 NIXL 经 UCX/RoCE 完成，侧信道端口为 **28202**。两条路径均经过实测。C373 的两台 Decode 合计接收约 20.09 TB NIXL 数据，传输失败与 KV 过期为零。

物理网络使用四台都可用的 `mlx5_bond_0` 至 `mlx5_bond_6`。UCX 使用 `rc,cuda_copy,cuda_ipc,self`，RoCE GID index 为 `3`，各 rail 选择端口 1。线上服务端口 19181、19180、18080 保留给原服务。

## 软件、模型与参数

- vLLM 镜像为 `docker.m.daocloud.io/vllm/vllm-openai@sha256:01257a77db1a749f97a542431d40c89cbec750c2f1585282e5975b4872ea7b19`，vLLM 为 `0.1.dev25380+gf4c96184b`。
- Dynamo 1.8.0 从提交 `ec06c09e7232e24f6faeec4069acdc61e4379916` 构建，四台从租约目录下 `dynamo-build/runtime-ec06c09` 挂载。Mooncake 版本为 0.3.14。
- 主模型路径为 `/data/b300/models/Kimi-K3.1-Pro`，草稿模型路径为 `/data/b300/models/Kimi-K3.1-Pro-DSpark`，容器内分别挂载至 `/model` 和 `/draft`。对外模型名为 `moonshotai/Kimi-K3.1-Pro`，模型上下文上限为 **1,048,576 token**。
- 两侧 worker 都使用 `--enable-multimodal`，Prefill 在本机执行图像编码，Decode 额外使用 `--enable-mm-embeds`，接收拆分请求中的多模态输入。纯文本基线的两侧使用 `--language-model-only`。 [Dynamo 固定版本的多模态 P/D 启动示例](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/examples/backends/vllm/launch/disagg_multimodal_p_d.sh)
- 003 所用基础服务镜像为 `bitnamilegacy/etcd:3.6.1` 和 `nats:2.11.4`。Mooncake master 使用同一份固定 vLLM 镜像里的二进制。

| 参数 | Prefill | Decode |
| --- | --- | --- |
| 并行度 | TP8、DCP8、EP8 | TP8、DCP8 |
| 执行 | `--enforce-eager`，MegaMoE，EPLB | `latency_specialized`，ReplaySSM，FlashInfer autotune |
| 最大序列数 | 32 | 128 |
| 显存利用率配置 | 0.97 | 0.98 |
| Prefill 调度 | 长 Prefill 阈值 4,096，实际默认每步 token 预算 16,384，异步 KV load 上限 4 | 异步 KV load 上限 2 |
| CUDA Graph | Eager | 24 至 768 行，每 24 行一个档位。启动日志确认 PIECEWISE、FULL 各 32 档，每卡约 5.42 GiB |
| KV 模式 | FP8 KV、704-token 前缀匹配、4,096-token Mooncake store chunk | 同左。使用 `mxfp4` indexer KV 和 `bfloat16` indexer logits |
| KV 连接器 | `MultiConnector` 包含 `NixlConnector` 和 `MooncakeStoreConnector` | 同左 |
| DSpark | 5 个草稿 token，`rejection_sample_method=synthetic`，接受长度 3.81 | 同左，适用于本次吞吐复现 |

Frontend 使用 `least-loaded` 路由与 1 秒会话亲和。Mooncake master 的内存驱逐高水位为 0.95，单次驱逐比例为 0.02，默认 KV 租期配置为 60,000。正式多模态参数以 003 上的 `/data/b300/rsi-k31-four-20261205/evidence/dynamo-2p2d-multimodal.json` 为准。原纯文本参数在同目录的 `dynamo-2p2d-c640.json`。

多模态实际启动后，每台 Prefill 的 GPU KV 容量为 8,614,343 token（24.17 GiB），每台 Decode 为 16,419,562 token（41.27 GiB），分别比纯文本配置低 4.13% 和 3.26%。两台 Decode 都捕获了 32 档 PIECEWISE 和 32 档 FULL CUDA Graph，服务图占用约 5.42 GiB/卡。Mooncake master 有 32 个 rank 客户端，实测注册容量 5.94 TiB。

## 启动顺序

以下步骤用于在已授权的实验租约内启动或重建。四台需备齐固定镜像、模型、运行时和对应节点的同一份配置，且实验 GPU 可用。启动脚本会检查节点地址、镜像 digest、租约定时器和到期时间。复用至新租约时，将工作根目录、配置内的地址、租约名和截止时间一并更新。

在每台机器的 Bash 会话中定义启动函数，并将 `node_ip` 设为表中的本机内网地址。填入本次或新的已批准租约信息。

```bash
root=/data/b300/rsi-k31-four-20261205
config="$root/evidence/dynamo-2p2d-multimodal.json"
lease=rsi20261205-four
deadline=2026-12-07T07:00:00+08:00
image=docker.m.daocloud.io/vllm/vllm-openai@sha256:01257a77db1a749f97a542431d40c89cbec750c2f1585282e5975b4872ea7b19
rails=mlx5_bond_0:1,mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1

start_role() {
  local role="$1"
  systemd-run --unit="rsi-k31-four-dynamo-$role" /opt/aiext/bin/python3.12 \
    "$root/benchmarks/launch-dynamo-2p2d.py" "$role" \
    --root "$root" --config "$config" --lease "$lease" --deadline "$deadline" \
    --host "$node_ip" --image "$image" --rails "$rails"
}
```

1. 在 003 执行 `node_ip=192.0.2.13`，按顺序执行 `start_role etcd`、`start_role nats`、`start_role mooncake`、`start_role frontend`。检查 etcd 健康端点、Mooncake 指标及 NATS 的实验端口。
2. 在 003 和 002 分别设置本机 `node_ip`，各执行 `start_role prefill`。在 004 和 005 分别设置本机 `node_ip`，各执行 `start_role decode`。两类 worker 可并行加载。
3. 等待四台 worker 健康检查返回 HTTP 200，确认 003 前端列出模型，再执行长输入和图像流式验证。Decode 首次启动包含图捕获和自动调优。

## 验证与访问

在 003 上检查四台的服务和共享池。

```bash
for endpoint in 192.0.2.13:28181 192.0.2.12:28181 \
                192.0.2.14:28182 192.0.2.15:28182; do
  curl --noproxy '*' -fsS "http://$endpoint/health"
  printf '\n'
done
curl --noproxy '*' -fsS http://127.0.0.1:28180/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:9003/metrics \
  | grep -E '^master_(active_clients|total_capacity_bytes|allocated_bytes) '
```

多模态启动验证覆盖八条长文本流式请求与八条带图长输入流式请求。八条图像响应全部通过颜色检查，两台 Decode 各收到 2,989,096,960 字节 NIXL KV，传输失败为零。在 003 上可执行以下验证。

```bash
/opt/aiext/bin/python3.12 "$root/quality/smoke_dynamo_images.py" http://127.0.0.1:28180 \
  --decode http://192.0.2.14:28182 --decode http://192.0.2.15:28182
```

在 003 上可逐档复现图文压测。

```bash
bash "$root/benchmarks/run-dynamo-image-profile.sh" "$root" "$deadline" 240
bash "$root/benchmarks/run-dynamo-image-profile.sh" "$root" "$deadline" 373
```

已归档的图像验证在 `$root/evidence/dynamo-2p2d-multimodal-image-smoke.json`。文本复测索引在 `$root/runs/dynamo-2p2d-multimodal/probe-points.json`，图文逐请求、聚合指标和日志位于同一目录下的 `image-240-20261206T182202Z` 和 `image-373-20261206T183901Z`。原纯文本的搜索索引在 `$root/runs/dynamo-2p2d-c640/search-points.json`。AgentX 文本复测使用 `$root/benchmarks/search_agentx_concurrency.py`。

从本机访问实验 API 时，可经 003 的 SSH 隧道访问回环端口。使用本机已有的 SSH 凭证。

```bash
ssh -N -L 28180:127.0.0.1:28180 -p "${SSH_PORT:-22}" "${SSH_USER:?set SSH_USER}@${SSH_HOST:?set SSH_HOST}"
```

## 7.19 TiB Mooncake 对照

002 和 003 的 Prefill 以 `$root/evidence/dynamo-2p2d-multimodal-mooncake-p270.json` 启动，每 rank 注册 270 GiB。004 和 005 的 Decode 使用本手册主配置，每 rank 注册 190 GiB。Mooncake 共有 32 个客户端，注册容量合计 7.1875 TiB。扩池后通过了八条长文本和八条带图的流式验证。

| 文本并发 | 输入 tok/s | 输出 tok/s/GPU | 平均 TTFT（s） | TTFT P90（s） | 平均 TPOT（ms） | P 端前缀命中 | SLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| C368 | 967,627 | 233.22 | 9.818 | 16.475 | 18.17 | 95.14% | 达标 |
| C369 | 963,150 | 231.51 | 10.688 | 18.208 | 18.21 | 95.09% | 超标 |
| C370 | 962,678 | 232.99 | 10.451 | 17.550 | 18.26 | 94.98% | 超标 |
| C373 | 971,520 | 235.09 | 10.459 | 18.380 | 18.28 | 94.91% | 超标 |

种子 42 的相邻边界为 **C368 达标、C369 超标**。 表格采用同一 AgentX 1.0.14 文本负载，种子 42，900 秒正式窗口。对应索引在 `$root/runs/dynamo-2p2d-multimodal-mooncake-p270/probe-points.json`。

本轮实验服务由租约定时器于北京时间 **2026-12-07 06:55** 清理。本文档存放在 003 的 `/data/b300/kimi31pro-dynamo-2p2d-deployment.md`。

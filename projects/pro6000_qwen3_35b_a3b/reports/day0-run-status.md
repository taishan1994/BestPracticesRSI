# 单卡部署执行记录

2026-12-07 09:39 UTC 在 compute-a.invalid 启动等待任务 PID 1172181。任务等待官方 Docker Hub 拉取 PID 1155640，启动时两进程均在运行。镜像摘要及测量结果仍待生成。

- 状态日志：实验目录下的 runs/day0-after-pull.log
- 部署证据目录：runs/deployment-20261207T093905Z-3eWZZY
- 就绪检查：固定镜像 RepoDigest，核对 FP8 权重与 GPU 0，启动模型服务
- 质量检查：模型列表、聊天、推理解析、工具调用、图片请求
- 测量：质量检查通过后运行冻结的并发 1、4、8 基线矩阵
- 启动前检查：服务器上 Bash 脚本语法检查和 Python 冒烟脚本编译通过，模型软链接指向 33 个权重分片

## 压测证据补充

冻结基线的运行脚本显式采集 TTFT、TPOT、ITL 的 p50、p95、p99，并保存逐请求输入输出长度、错误及种子。九轮结束后生成 summary.csv。服务器通过了语法检查和两组构造数据回放：九轮均满足协议时通过，一条输出从 256 改为 255 token 后对应轮次被判为无效。当前节点已有的 vLLM 0.34 镜像确认了所用 CLI 参数，目标 Qwen4 镜像的运行行为仍待实机确认。参数来源：https://docs.vllm.ai/en/latest/cli/bench/serve/

## 官方镜像就绪与服务启动

2026-12-07 10:00 UTC，DaoCloud 按固定官方清单摘要拉取成功，两个来源的本地 RepoDigest 均为 sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286。接续任务 PID 1186394 已启动 qwen4-pro6000-gpu0，Docker Inspect 核实设备仅为 GPU 0，端口绑定为 127.0.0.1:18000。
vLLM 版本 0.1.dev26393+gf247de72b，日志已解析 Qwen4MoeForConditionalGeneration。约 10:01 UTC 查询模型列表时服务仍在初始化。镜像、容器、协议哈希及 GPU 监控记录在目标节点 runs/deployment-20261207T100037Z-kk1OIe。

## API 就绪，冒烟通过

10:10 UTC，GPU 0 实例完成引擎初始化。服务日志报告端到端引擎预热与 KV 初始化 412.41 秒，CUDA 图捕获后最终上下文上限 1,048,576 token，KV 可用预算 43.98 GiB。FlashInfer 日志确认实际选中 CAKE 稀疏注意力路径。
10:11 UTC，/v1/models 返回 /model，API、聊天、推理解析、工具调用和图片冒烟全部通过。请求及响应保存在目标节点 runs/deployment-20261207T100037Z-kk1OIe/smoke/。
基线目录为 runs/baseline-20261207T101058Z。并发 1 第一轮预热完成后已进入正式 50 请求采样。预热期间日志有首次 Triton 内核编译警告。正式结果完成后按冻结协议检查请求数、输出长度以及受编译影响的延迟。

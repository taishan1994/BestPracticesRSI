# AgentX 并发拐点实验

窗口按北京时间 2026-12-04 22:00 至 2026-12-05 07:00 执行。22:00 后确认实际释放节点、线上入口状态及全部实验 GPU 空闲。每套部署使用同两台、16 张 GPU。实验入口 28180、worker 28181/28182、NIXL 28202。新租约在两端设 06:55 清理定时器，预留至 07:00 核验显存。

| 配方 | 初始参数与可比条件 |
| --- | --- |
| 双 TP8 | 每台一个独立 KSEO Dynamo/vLLM 实例和本地 Mooncake CPU 池，按会话分流，DSpark 4 |
| 原生 vLLM 1P1D | 参考 Dynamo 4P5D 逐角色配方。同两台各 TP8/DCP8，DSpark 2、P 固定分块 4096、D 关闭本地前缀缓存、NIXL/UCX |

固定 AgentX 1.0.14、语料 revision `23f152f6f0f9399a85901b89a6458def0ef16729`、同模型和 tokenizer、种子 42 和 1,048,576 token 配置上限。每点先由 AgentX 预热再进入正式窗口。每组按相同顺序构建缓存。保留每点的原始逐请求记录、窗口、失败、超时及上下文跳过。

## 判定和曲线

均值按正式窗口中有对应数据的成功请求计算。Mean TTFT ≤ 10,000 ms 且 Mean TPOT ≤ 50 ms 方可通过。TPOT 是从首 token 到输出完成的时间除以输出间隔数。无效或中止的回放记录原因并复查，不能充当超过延迟门槛的证据。逐请求通过率仍可作为说明，继续用两个均值判定本轮门槛。

初始探针 C64，正式窗口默认 300 秒。在通过侧按倍数扩展，或在失败侧减半直到得到上下界，再二分。先验证高并发下压测客户端自身未成为瓶颈。用 `--point` 补测低并发、外侧和拐点邻域。对临界点至少用 1200 秒窗口重跑通过侧及相邻失败侧，及时复查反转和近门槛噪声。出现反转时扩扫周围点并用种子 43 确认。未覆盖失败侧时将最高通过值明确记为已测下界。

横轴使用 AgentX 的 `output_token_throughput_per_user.avg`，纵轴使用 `output_token_throughput.avg / 16`。按并发升序连线并标注各点并发与 SLA 状态。绘制单独的基线、优化和未通过点。拐点以实测曲线中吞吐增益显著缩小的位置判定，与最大达标并发分别报告。单一 C20 点只作历史锚点。

## 运行入口

选择已分配节点中拥有经过验证离线缓存的一台作为固定客户端。通过现有实验部署脚本启动服务和采样。然后在客户端的固定 venv 中执行：

```bash
export EXPERIMENT_DEADLINE=2026-12-05T07:00:00+08:00
python benchmarks/search_agentx_concurrency.py http://PREFILL_OR_INGRESS_IP:28180 TOKENIZER_DIR NEW_OUTPUT
python benchmarks/search_agentx_concurrency.py http://PREFILL_OR_INGRESS_IP:28180 TOKENIZER_DIR CONFIRM_OUTPUT \
  --seconds 1200 --point PASS_CONCURRENCY --point NEIGHBOR_CONCURRENCY
```

先完成两组基线。1P1D 后续每次独立筛选一个因素，围绕已观测的边界复测。优先根据当轮运行与等待队列、P 分块时延、D 批量及 CUDA Graph 覆盖、NIXL 耗时选择变量。首选可测试方向为 P 固定分块 4096→2048、以及 D 的 DSpark 草稿数与 Graph 覆盖。依据每轮真实结果选择下一变量，追加 Dashboard 轮次并持续迭代到用户停止或实验窗口到期。上一轮 C20 任务卡的候选数不作为此次停止条件。

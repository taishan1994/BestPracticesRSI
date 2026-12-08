# Qwen4-35B-A3B 单卡 SPEED-Bench 基准

2026-12-07 在物理 GPU 0 上运行。GPU 为 RTX PRO 6000 Server Edition，使用官方 vLLM RTX PRO 6000 配方，FP8 权重、TP=1、NVFP4 KV、FP8 indexer、MTP3。

使用 NVIDIA SPEED-Bench v1.1 qualitative 全量 880 题。两档按顺序运行，使用同一份还原题集和 Qwen4 服务端聊天模板。temperature 为 1.0，top-p 为 0.95，top-k 为 20，seed 为 0，启用自然 EOS，客户端最大输出 4,096 token。

| 指标 | 并发 1 | 并发 4 |
| --- | ---: | ---: |
| 成功请求 | 880/880 | 880/880 |
| 失败请求 | 0 | 0 |
| 整卡输出吞吐（token/s） | 182.31 | 464.83 |
| 每请求输出速度中位数，端到端（token/s） | 186.82 | 120.08 |
| 每请求解码速度中位数，首 token 后（token/s） | 192.17 | 122.27 |
| 首 token 延迟 P50（ms） | 75.99 | 94.06 |
| 每输出 token 耗时 P50（ms） | 5.20 | 8.18 |
| 总输出 token | 1,561,504 | 1,569,933 |
| 输出长度中位数（token） | 1,040.5 | 955 |
| 输出达到 4,096 token 的请求数 | 221 | 225 |
| MTP 第三个草稿位置接受率 | 12.80% | 12.87% |

并发 4 的整卡吞吐为并发 1 的 2.55 倍，每请求解码速度中位数从 192.17 降至 122.27 token/s。这是两档各一次的同卡基准。vLLM 的公开成绩使用 B300，文章未公布抽样、随机种子、预热和输出上限，本次本机设置见上文。

按用户要求，后续优化对比使用固定 100 题，两套配置分别测并发 1 和 4。两档全量 MTP3 的第三草稿位置接受率均低于预设的 15% 筛选阈值，MTP2 进入这项对照。

## 可追溯记录

- 服务器运行目录 `/home/gob001915/pro6000_qwen3_35b_a3b/runs/speedbench-mtp3-20261207T110804Z-BHN2fJ`
- 汇总 `full-baseline-summary.json` SHA256 `b8e5686b258e80adf3060fd34c2586ce6b1f9c2a8f54598a687d56a14b10f27a`
- 并发 4 原始 `c4/result.json` SHA256 `e0b318eaa365bdc7895314dcdc349d1cb794d0ad2c4df0c75c14ab1abe5087df`
- 并发 4 客户端 `c4/bench.log` SHA256 `c26494043cd31363a249a1efb5cc306c0da43e62137f6f9be7da4a897c05a3ba`
- 并发 1 原始证据摘要与解码耗时分布见 [并发 1 报告](c1-report.md)。
- [vLLM 官方部署配方](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000&strategy=single_node_tp&preset=baseline)、[官方 Day-0 基准](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#small-model-exposed-overhead)。

# Qwen4 单卡长 prefill 调度上限筛选

候选保留 MTP3、16,384 批 token 预算和原 CUDA Graph 配置，仅以 `--long-prefill-token-threshold 4096` 限制长输入在混合批次中的单次 prefill token 数。与已确认的 16,384 配置使用同一 seed 1003、GPU 和固定长度请求序列。

| 负载 | 吞吐，基准 → 4,096 调度上限（token/s） | 变化 | 平均延迟，基准 → 候选（ms） |
| --- | ---: | ---: | ---: |
| 8,192→1，C8 | 34,093.78 → 33,348.78 输入 | −2.19% | TTFT 1,858.73 → 1,914.89 |
| 8,192→1,024，C47 | 1,772.77 → 1,557.53 输出 | −12.14% | TPOT 24.75 → 28.03 |

候选 550 条正式请求全部符合实际长度，前缀缓存命中增量为零。两档均达标，吞吐和平均延迟均向不利方向变化，保留原长 prefill 调度。结果为跨时段同种子筛选。

下一步用已确认的 MTP3 / 16,384 配置采集短时 CPU/GPU trace。画像重点为 C8 prefill 和 C47 混合解码。原始画像不参与无画像的 SLA 成绩。

- [对照 JSON](mean-sla-prefill-chunk4k-comparison.json) SHA256 `3a04ad5e33b4b515dc61d73954b799b1374453282d55bd4425cec013e4649a7d`。
- 筛选目录 `runs/mean-sla-prefill-chunk4k-screen-20261207T202810Z-beZOK4`。
- 画像目录 `runs/mean-sla-bt16k-profile-20261207T203154Z-GMU8e3`，进程 1614961。

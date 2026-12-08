# Qwen4 单卡按调度批次选择 MTP 草稿数

在 Triton MoE 的固定长度 C66 测点，00:39:19–00:44:24 UTC 的服务计数器记录了 214,205 次第三个草稿位置验证，其中 92,261 次接受，接受率 43.07%。该窗口用于定位 MTP 的候选参数。实际请求吞吐仍按完整测试窗口计算。

候选保留原生 MTP 和最大草稿数 3，使用同一 16,384 批 token 预算、Triton MoE、FP8 权重、镜像与 GPU。唯一配置变化是在调度批次不超过 48 个请求时用 3 个草稿 token，49–128 个请求时用 2 个。前一档覆盖此前的 C47 配对负载。配置通过固定镜像的调度查找函数验证。

服务配对以原 Triton MTP3 为对照，采用同一 seed 1012 的 C64、C66，并发每档提供 10C 个实际 8,192→1,024 请求。验收按整轮平均 TPOT ≤ 30 ms，核查精确长度与前缀缓存命中增量。额外采集草稿位置计数器，确认候选的第三位置验证次数占比下降。计数器范围包含每档的一次预热。

- 配方与测量脚本 `configs/screen-mean-sla-dynamic-mtp.sh`、`benchmarks/measure-dynamic-mtp.py`。
- 第三位置采样记录在 `runs/mean-sla-decode-graph-grid-20261207T230718Z-b7Qm0E/candidate-spec-telemetry.log`。
- GPU 0 配对已完成。第三位置验证占比降至 2.84% 和 2.62%，C64、C66 吞吐分别下降 1.15% 和 0.57%。C66 平均 TPOT 为 30.10 ms。保留固定 MTP3。见 [完整结果](mean-sla-dynamic-mtp.md)。
- [Triton MTP3 C64 实测基线](mean-sla-moe-triton-limit.md)。

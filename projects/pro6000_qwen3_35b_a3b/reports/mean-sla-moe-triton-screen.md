# Qwen4 单卡 Triton MoE 筛选

保持 MTP3、16,384 批 token、固定镜像和权重，只将 MoE 后端从 auto 设为 Triton。基准启动时为 `TritonOrDeepGemmExperts`，画像中观察到实际 DeepGEMM 内核。候选日志显示主模型 40 层和草稿模型 1 层专家均使用 `TritonExperts`。

| 负载 | 吞吐，基准 → Triton（token/s） | 变化 | 平均延迟（ms） |
| --- | ---: | ---: | ---: |
| 8,192→1，C8 | 34,093.78 → 32,324.00 输入 | −5.19% | TTFT 1,858.73 → 1,957.95 |
| 8,192→1,024，C47 | 1,772.77 → 1,875.94 输出 | +5.82% | TPOT 24.75 → 23.37 |

两档均达标，候选 550 条正式请求全部符合精确长度与零新增前缀缓存命中要求。结果为跨时段同种子筛选。当前候选有明确的 prefill / decode 取舍。独立复验分别使用 seed 1002、1003、1004，每对同请求、独立启动，第二对换序。依据重复结果判断不同负载的适用性。

### 第一对独立复验

Seed 1002 每侧完成 550 条精确长度请求，前缀缓存命中增量为零。Prefill C8 从 34,192.40 降至 32,951.41 输入 token/s（−3.63%），平均 TTFT 从 1,853.31 升到 1,921.21 ms。Decode C47 从 1,758.02 升至 1,920.44 输出 token/s（+9.24%），平均 TPOT 从 25.10 降至 22.75 ms。两项负载均达标，第二对正在按反向顺序进行。

GDN Triton 对照已排队，继续使用 MTP3 / 16,384 / auto MoE，只设 `VLLM_GDN_DECODE_KERNEL=triton`。与当前 MoE 候选的变化保持独立。任务等待同一 GPU 锁，进程 1649387，目录 `runs/mean-sla-gdn-triton-screen-20261207T211804Z-zZgYRg`。

- [配对数据](mean-sla-moe-triton-comparison.json) SHA256 `63792112a4866015271d02ed22191ff15db7b6683aa64468312723d5f9d8c032`。
- 筛选目录 `runs/mean-sla-moe-triton-screen-20261207T204933Z-udT5OG`。
- 三对复验 `runs/mean-sla-moe-triton-verification-20261207T210216Z-IHhGYK`，进程 1637742。
- [第一对复验 JSON](mean-sla-moe-triton-verification-seed1002.json) SHA256 `dd3f7073cf1557f9b5bdec99cba3dc80a642ed1d62b3e9382afdb52d5c995d72`。

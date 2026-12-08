# Qwen4 GPQA Diamond 精度对照

沿用 DeepSeek-V4.1-Flash 结项方案的 GPQA Diamond、EvalScope 1.14.1、C8、temperature 1、top-p 0.95、high reasoning 和 32,768 token 上限。按本轮优化对照的范围，各侧使用同一份固定 100 题。Qwen4 请求显式指定 top-k 20，匹配已锁定模型的 generation config。两侧用 seed 947。评估沿用 EvalScope 原生 GPQA 提示词、选项顺序和评分。 [EvalScope 1.14.1 GPQA 适配说明](https://evalscope.readthedocs.io/en/v1.14.1/benchmarks/gpqa_diamond.html)

题源为 EvalScope 指定的 ModelScope 数据集，`train.jsonl` 使用 revision `a80d702519042a0dadaff048289cc008839a8e22`，SHA256 `514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f`。从 198 个唯一题号以固定哈希顺序选 100 个，保留源顺序。样本包含物理 36 题、生物 10 题、化学 54 题，两次生成的字节一致。样本 SHA256 为 `04ec1e2eb959bec9650184f283e206a74b7d2b673b789d9259be67834fe9af44`。 [ModelScope GPQA Diamond](https://modelscope.cn/datasets/AI-ModelScope/gpqa_diamond/summary)

镜像、权重、GPU 0、MTP3 和 16,384 批 token 与已验证的 Triton MoE 性能对照一致。Auto 与 Triton 各自重启后通过相同冒烟测试，再提交相同题集。汇总逐题比对请求和乱序后的正确选项，保留原生准确率、解析失败、停止原因和配对异同。该样本用于本机配置比较。

离线预检对本地模拟端点进行了两轮各两题的真实 EvalScope 请求，确认请求采样、输出上限、推理强度和种子均传入，原生评分与逐题汇总相符。预检用于核对工具链。正式模型评估已加入同一 GPU 锁的队列。

Auto MoE 与 Triton MoE 分别答对 79/100 和 82/100，请求错误为零。两侧达到生成上限且未提取到答案的题数分别为 9 和 8，均保留在分母。逐题核对原生评分、响应 ID、提示词和乱序后的正确选项。见 [完整配对结果](gpqa-moe-triton-comparison.md)。

- 评估脚本 `quality/gpqa-quality.py` 和 `configs/verify-gpqa-moe-triton.sh`。
- 题源、环境依赖、模拟预检与样本正文保存在服务器 `runs/gpqa-quality-prep-20261207T231013Z-IH8GRD`。
- 正式任务日志 `runs/gpqa-moe-triton-job.log`，进程 1729364。

# Qwen4 GPQA Diamond 的 Auto 与 Triton MoE 精度对照

RTX PRO 6000 SE 单卡，TP1、MTP3、16,384 批 token。两侧使用同一固定 100 题和 EvalScope 1.14.1 原生评分。C8、seed 947、temperature 1、top-p 0.95、top-k 20、high reasoning、生成上限 32,768 token。请求和打乱后的正确选项逐题核对，两侧各 100 条成功评分。

| 配置 | 原生正确数 | 没有解析出答案 | 停止原因 | 输出 token |
| --- | ---: | ---: | --- | ---: |
| Auto MoE | 79/100 | 9 | max_tokens 9、stop 91 | 644,893 |
| Triton MoE | 82/100 | 8 | max_tokens 8、stop 92 | 628,638 |

Triton 相对 Auto 的样本正确率变化 +3 个百分点。两侧同对 77 道，同错 16 道，只有 Auto 答对 2 道，只有 Triton 答对 5 道。两侧提取答案相同的题数为 92。双侧配对精确检验 p=0.4531，统计单位为本次固定题集中的题目。

- [评估协议及题集来源](gpqa-moe-triton-protocol.md)。
- [原生配对汇总 JSON](gpqa-moe-triton-comparison.json) SHA256 ff3ab06e57fb7725b4227b8f8d142b2656e05d2360d86fa8172dddeaefc51c9f。
- 原始记录 runs/gpqa-moe-triton-20261207T231641Z-rNArn0。

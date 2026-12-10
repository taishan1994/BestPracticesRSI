
# R38 GDN Prefill 状态路径基线诊断

R36 是关 Prefix Cache 的当前配方。正式对照沿用 RTX PRO 6000 SE 的 GPU 2、种子 1021、固定请求长度和原 CUDA Graph 配置。Prefill 测 8,192→1，Decode 测 8,192→1,024，双方每场景各一次。平均 TTFT 门限为 2,000 ms，平均 TPOT 门限为 30 ms。 [R36 配对](mtp-int8-fused-input-service.json)

| 方向 | 基线证据与候选 |
| --- | --- |
| 调度 | CPU 序列长度上界等于当前查询长度时，证明批次没有历史状态。单次元数据判断供同一批 GDN 层复用，正式路径无需为判断而同步 GPU。 |
| 计算 | 保持 FlashInfer 及其自动上下文并行选择。回放中关闭上下文并行后，8,192 行单序列的输出和状态出现差异，说明该路径需要独立核验。 |
| 访存 | 原路径把状态收集到 BF16 缓冲，再转为 FP32，计算后将 FP32 最终状态散射回 BF16 状态池。直接 FP32 收集减少中间读写。全冷批次按索引写回 BF16 状态池，省去整批初始状态和最终状态的独立搬运。 |
| 通信 | 本轮使用 TP1 单卡，两种写回方式都没有跨卡通信。 |
| 计算与搬运重叠 | 固定同一执行流和计算分派，目标是省去依赖链中的状态搬运。整段延迟以同 GPU 的配对结果为准。 |

局部回放覆盖 12 组冷、混合状态收集与 4 种 FlashInfer 工作量。全冷状态池直写覆盖多个逻辑行数和非连续外层步长，独立服务校验同时包含有历史状态的长请求。本轮未采集状态搬运的 Nsight Compute 字节计数和 MFU/MBU。 [FP32 收集](gdn-prefill-gather-fp32.json) [状态池回放](gdn-prefill-indexed-pool.json) [真实请求审计](gdn-prefill-state-service-audit.json)

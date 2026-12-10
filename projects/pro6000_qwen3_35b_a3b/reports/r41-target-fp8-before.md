# R41 主模型词表 FP8 上界候选

正式基线沿用 R36。候选复用 R40 的贪心验收派发和 BF16 精算，将区间上界矩阵改为经过单调映射的 FP8 E4M3 暂存，并采用 64×128×64 分块、4 warp、四级流水线。FP8 暂存与分块分别在真实输入上比较，同批服务审计对照原生 vLLM。 [FP8 暂存回放](target-int8-fp8-upper-replay.json) · [GPU 流量](target-int8-fp8-upper-hardware-counters.json) · [分块回放](target-fp8-bounds-tiles.json)

真实草稿后缀跳过和行打包作为独立诊断保留。FP8 路径使用行打包的中位局部收益为 0.54%，覆盖的单批中出现退化。候选采用完整行的精算分块。 [后缀打包回放](target-rejection-packed-replay.json)

独立审计通过后，在同一 GPU 2 上使用种子 1021 与关闭 prefix cache 的相同请求集。两侧各执行一次 Prefill 和 Decode，保留运行时缓存配置、测量窗口命中计数、实际派发和显存占用。

服务内同批审计覆盖 292 行和 320 行，确认四级流水线的 FP8 上界派发。153 条 8,192 token 输入请求均完整生成 192 token，核对了输出与接受、拒绝计数。API、对话、思考、工具调用和图片烟测也通过。 [同批服务审计](target-fp8-service-audit.json)

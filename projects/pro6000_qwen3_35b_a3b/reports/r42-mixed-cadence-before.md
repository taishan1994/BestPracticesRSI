# R42 混合调度诊断

以关闭 prefix cache 的 R41 为对照。混合画像中单步常为 16,384 个输入 token，主模型的 FP8 词表验证路径在该窗口没有派发。R41 首批 73 条 Decode 请求平均 TPOT 为 28.87 ms，后续 657 条为 27.52 ms。 [R41 画像](r41-prefix-cache-off-profile.json) · [正式请求分段](target-fp8-r41-decode-phases.json)

在同时存在 Prefill 和至少 32 条可推进的 Decode 请求时，每四步最多插入一个 Decode 优先步，复用原调度器的 Prefill 延后路径。其余步骤执行原有调度。使用与 R41 画像一致的请求形状和种子，观察 Prefill 是否继续推进、首批 TTFT/TPOT 和稳态 GPU 时间是否改变。正式吞吐和看板点需由关闭画像的配对测量产生。

R42 使用同一 R41 镜像和种子 1021，在关闭前缀缓存的单卡服务完成三段诊断。全轮记录 6 个有至少 32 条可推进请求的 Decode 优先步，步号均间隔四步。混合画像的前 16 个调度步里，R41 为 16 个混合步，R42 为 12 个混合步与 4 个纯 Decode 步。两侧每秒调度的 Prefill token 从 33,573.91 到 32,650.53（−2.75%），Decode token 从 406.50 到 494.34（+21.61%）。两段窗口的工作量不同，以上是调度率。纯 Prefill 窗口两侧都调度 65,536 token，稳态 Decode 两侧都是 32 步、9,344 token。8 条 Prefill 和 73 条 Decode 请求均达到指定输出长度，运行时缓存关闭且命中为零。 [调度画像](r42-mixed-cadence-profile.json)

R42 的画像请求波包含 profiler 导出开销，正式配对关闭 profiler。配对与 R41 使用同一镜像、工作负载和 GPU，只增加同批画像验证过的只读调度器文件。两侧均使用种子 1021，每侧每场景各测一次。

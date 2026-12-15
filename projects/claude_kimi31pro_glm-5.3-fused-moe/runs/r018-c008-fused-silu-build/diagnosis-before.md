# R018：C008 pair-reducing SiLU——重试构建与配对

R017的唯一失败是shell在Python启动前打开不存在的日志目录，未开始编译。C008源文件此后未修改，本目录是实际GPU构建、nominal和配对的运行记录；不把R017的shell错误解释成CUDA或数值结论。

C004/C008继续使用同一GPU reference state_dict。物理设备只通过UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`暴露，NVML仍代理工具中的物理GPU6。候选主改变为w1 gate/up持久交织，第一GEMM的pair-reducing epilogue执行带BF16中间舍入的SiLU-mul，w2 GEMM/其他路由/归并不变。第一GEMM public问题维度仍为(4096,token count,K)，不要误将M减少至2048；专用epilogue将输出stride清为2048。R018的源路径和源哈希与R017记录相同，command line、launcher元数据与raw compare日志均留档。

R011的`prepare_output_directories`仅能在Python启动后运行。这次通过新`run_logged.py`在启动子进程之前创建日志父目录并拒绝覆盖旧日志，避免再次发生R008/R017启动损失。该框架工具不修改比较协议或计时，CPU行为测试另行留证。

目标档位T=1/8192/1000/512，seed 2026、每候选10 warmup、15 samples×3轮、AB/BA和逐样本L2 flush。使用每个call前后的SM/memory/event reasons，只有整轮所有时钟括号相同的轮给speedup。若失败，保留实际编译/校验阶段，不虚构耗时。包layout/数值通过不能作为端到端达标，后验仍须54组合+9/9 audit+官方六档。

融合的另一个项目经验只作为风险提示：`knowledge/confirmed/kimi-linear-decode-sm120.md`曾记录不同kernel把gate/up归约与激活融合未获稳定收益，因此必须按本任务整步绝对延迟判断，而不能仅凭删除kernel/逻辑流量推算给分。仓库notion不替代本项目raw证据，没使用外部网站其他模型的优化trace或solution。

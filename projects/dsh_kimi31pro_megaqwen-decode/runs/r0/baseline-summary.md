# R0 baseline 正确性及初步测量状态

- 原始`check.py`: PASS，三 seed 的128/256/512与 seed42 8192长点已完整覆盖，语言门 cuda_raw。
- 原始`benchmark.py`当前已观察到（median5）：ctx2048 D64 `1407.440 tok/s` （2.81% peak），ctx8192 D64 `448.674 tok/s`（0.897%）。
- これらの原生数据不是猜测/静态模型，是物理GPU5固定环境（SM2422MHz采样，功耗145W上下）上，通过合法真实 prefill 并取指定五次中位。
- 32k/128k和geomean尚**未获得**，不得用小subset写成完成分数或第一。
- 排除的时间问题与算法问题：FP32->BF16 random cast改变了输入、每层重复拼接fresh_random的错误State Flow，已由regular full check完整修复验证；非性能收益表格不能扣分给kernel耗时。
- 主要诊断方向：attention以每head161 CTA访问位置；每两个 Q共享KV组仍分别读`K/V`且每个位置走warp reduce+exp重复。候选是GQA同组Q共享/KV平铺、splitcontext并按sequence合并runtime_minimal、提高每 CTA K/V缓存边界和并行位置数，仍需逐阶段profile证据。

下一次入口：四档完成后写整体baseline，GPU阶段/局部profile用timeline events而不是附在计时模块里的profiler偷换统计。保持原check DOCUMENT wording及frequencies。
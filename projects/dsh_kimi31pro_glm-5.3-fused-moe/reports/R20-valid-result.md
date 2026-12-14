# R20: 通过完整原检查与全形状原生计分的选择性 MoE 优化

## 结论（仅针对当前已完成的实际验收）

- **R20 是当前最佳已验证实现**：原生六形状 root line geomean **8.50%** (`peak_fraction=0.0850`)，原始 `benchmark.py` `RESULT: OK`。
- **完整原 `check.py PASS`**：同一份 candidate 包完成所有六个形状、三组 seed、原始数值压力校验。
- 过去 best R12 = **8.46%**。R20 高 **0.04 个百分点**，比值约 **1.00473×**。这不是宣称全局大幅领先，也不是由单个形状的局部时间样条估算得来的。
- **仍需继续超过公开榜首 11.30%**：R20 尚未满足该超榜目标，不能把当前小幅增长写成任务已完成。

## 与当前源码及证据的绑定

- `candidates/r20/solution.py`，SHA256 **`ac766dd47f55417010d828a7d2daec6dfaeea39aa02756d125fa40f9a183a63b`**。
- `candidates/r20/r20_cutlass_grouped.cu`，SHA256 **`6a84027b2e1460aa85d47739e929222c990b7af9133487108aa789d58cec303f`**。
- 原 `check.py` 的执行记录：`runs/r20/check-pass.log`：sidecars=1，`cuda_language: ok framework=cutlass evidence=global_kernel,cutlass_cpp`，`PASS`。
- 原 `benchmark.py` 的执行记录：`runs/r20/benchmark.log`，`peak_fraction: 0.0850`、`RESULT: OK`。
- 参照差分：`runs/r20/diff.log`，T=1/129/512/1000 均 `bad=0`，max为0.015625/0.03125，仅作为开发筛查而非原检冒名。

## 实际计算及关键修改

- **`16 < T <= 512`**：真实每 expert row-count 的 CUTLASS grouped GEMM，仍直接读取原始 BF16 参数表，使用正确的 source/weight 路由与 FP32 累加/散列归约。
- **C++ host metadata** 从每 owner/count 的 PyTorch `.item<T>()` 逐一索引，改为 contiguous CPU 指针直接读取。`active_cpu`、`counts_cpu`仍在当前forward中从实际device计数构造，gemm的stride/row offset也随行权ID重算，**不缓存输出或routing结果**。
- **T<=16** 保留 R12 的原四warp weighted-down 以及完整 shared expert 计数：每slot陈述的code math没有裁剪收益标签来省略topk。
- **T=1000及其余大T** 保留已验收R12的分组 BMM 路径，不把早先已经同频证为后退的整体CUTLASS小M方法强推过去。
- 使用原版 timing：每形状10warmup、15 CUDA-event trials取median；阵列128MiB L2 flush隶属 timing函数内部，而未把它当作forward计算。

## 原生全形状结果

| T | ms | TFLOPS | shape peak_fraction |
| ---: | ---: | ---: | ---: |
| 4096 | 12.583680 | 147.447 | 0.2949 |
| 4127 | 12.639904 | 147.902 | 0.2958 |
| 1 | 0.382176 | 1.185 | 0.0024 |
| 8192 | 18.294527 | 202.839 | 0.4057 |
| 512 | 9.392224 | 24.694 | 0.0494 |
| 1000 | 9.956352 | 45.497 | 0.0910 |

**全局 root line geomean：0.0850 = 8.50%，RESULT: OK。**

## 选择依据与频率条件

来自 `runs/r20/paired.json`，A/B全程在GPU6，基线为R12原件：
- T512 accepted三对：R12约9.643648ms、R20约9.382880ms，约 **2.7%更快**；双方开始及结束SM/MEM均一致，另外一次不满足时钟一致的样本仍保留未接纳。
- T1000 accepted三对：R12约10.049184ms、R20约10.047200ms，呈近中性。这**抵消了R19在T1000慢1.4%-1.6%的不利影响**。
- R19中的 C++/CUTLASS两主kernel在实际 T512 profile中占约8.666ms，说明kernel本身是主要工作；CPU profile里的大头不能混淆为原瞄定时延。这些测量实际指出了逐标量 `active[e].item<T>()` 元数据处理可优化的价值，但仅通过完整forward再测才能兑现。

这些 accepted 是**每个独立pair的双端clock equal**，不是宣称GPU已锁频。跨日完整原生run与其它的自然DVFS/cache差异不任意丢掉。最终 **原生 score 真实为8.50%**，与上述局部 timing 选择相容。**外源材料没有使用其它模型的优化轨迹**。

## 后续方向

- 当前只有已验收的小幅全局提升；局部3%不等同于为全局带来同等增幅，也不是达成11.30%。
- 接班工作应从本 **R20具体source和native8.50%**出发，重新找法定参考下的主中 T GEMM/candidate资源瓶颈，而不是重复已经寿负的global M重排、无成文`_source/usr` WMMA owner差错或全量weight子集复制。
- 本记录不把weight transposition预先拷贝的去除当作计时收益，不把profile CPU窗口当作法定总分，也不赋于failed/not_promoted试图事件新的全局成绩。

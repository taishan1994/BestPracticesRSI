# R21 CUTLASS 浅流水 tile 变体：数学合格，但不晋升

## 实测结论

- 源位置：`candidates/r21/solution.py` 与 `candidates/r21/r21_cutlass_grouped.cu`。
- 从完整已经验 R20 派生，仅将 CUTLASS `Grouped<TGEMM>` 从 **32×128×32 / warp16×64×32 / 5-stage** 改到 **16×128×64 / warp16×64×64 / 3-stage**；另外将wrapper/cuda build身份分开。
- 保留CPU `data_ptr`读取当前active/count，R12小token weighted-down，T1000/大T原BMM fallback和BF16原参数，**不**尝试新生成的WMMA owner mapping、低精度量化或者output/routing缓存。

## 正确性与速度

`runs/r21/diff.log` 在原参考 T=1/129/512/1000均为bad=0，max 0.015625/0.03125，这只是开发差分而不是完整原检。

`runs/r21/paired.json` 的 **T=512、当前R20 base** 对照呈现三对一致SM/MEM的有效样本：

| Accepted attempt | R20 ms | R21 ms | R20/R21速度比 |
|---|---:|---:|---:|
| 2 | 9.502528 | 9.539904 | 0.99608 |
| 3 | 9.494144 | 9.545696 | 0.99460 |
| 4 | 9.533472 | 9.555648 | 0.99768 |

另有**两次时钟不匹配**被保留，没有当成等量/优胜或删除。新tile的 **T=512 比当前R20略慢约0.2%-0.5%**，没有满足直接进入原检、全形状原生评分的晋升信号。它因此标记为**未采用/负向实验**。

## 避免错误结论

- 早先同样tile在更小T=129取得优异 表现，不能代替任务的T512最小期望优势。
- 某个tile模板的寄存器/K深度理论上更少并不自动等于全局原基线更高。**原始`time_fn`的完整forward是**在**路由、原权重、SwiGLU、scatter与shared专家路径一起执行**的条件下采样的。
- 此处没有新的完整原检PASS或新全六形状 score，可以也没有用旧R12/R20的PASS替换这个变体。
- 公开**11.30%**目标没有发现新进展。最真实的当前best之照旧数据是 R20=8.50%，见 [R20报告](R20-valid-result.md)。

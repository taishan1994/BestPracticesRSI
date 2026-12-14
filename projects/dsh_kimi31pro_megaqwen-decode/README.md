# MegaQwen Decode · KernelBench CUDA

CLI **deepseek-harness** · 模型 **kimi-3.1-pro**

RTX PRO 6000 Blackwell Server Edition · GPU 5 · 单卡 · [任务定义](task.yaml)

**保留候选 R24 · 1,798.63 tok/s/GPU**。原始正确性检查 PASS，benchmark 返回 RESULT: OK。实验目标 > 4,000 tok/s/GPU，尚未达到。成绩来自本地历史测量，不代表线上排名。

上下文 2K / 8K / 32K / 128K，分别解码 64 / 64 / 32 / 16 步，取四档 solution 的 tok/s 几何均值，越高越好。 R24 相对 R21 单轮提高 0.80%。R25–R28 均通过原检，四档几何均值均低于 R24。单轮观测尚未独立复验。

## 关键文件

- [完整计时日志索引](measurement-index.md)

- [solution.py](kernels/megaqwen_decode/candidates/r24/solution.py)
- [naive_kernels.cu](kernels/megaqwen_decode/candidates/r24/naive_kernels.cu)
- [runs__r24-fast-gqa-exp-v1__rc0__evidence__docker-logs-full.log](runs/r24-fast-gqa-exp-v1/fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__docker-logs-full.log)
- [结果与文件 SHA-256](results.json) · [图表轨迹](observability/trajectory.json) · [全部 23 条记录](observability/iterations)
- [本地评分器及复现方法](../../benchmarks/kernelbench-cuda/README.md) · [硬件验收](hardware/acceptance)

## 轨迹

[逐轮测量核对与证据覆盖范围](audit.md)

R6 仅保留历史摘要分数。R15 原检通过的是修复版。R16 有节点更新与主机循环两版。R18 和 R19 主测实现仅留有哈希，候选目录里的同编号源码属于另一实现。

每轮以主测量绘图，复测、对照与局部诊断另列。空值表示该记录没有全档分数。

| 候选 | 四档解码吞吐几何均值 · tok/s/GPU ↑ | 实验记录 |
| --- | ---: | --- |
| R0 | 220.34905 | [修复decode随机序列与层状态传递后建立R0合法基线](observability/iterations/r0-baseline-validated-initial.json) |
| R1 | — | [R1 · 2K 局部筛选](observability/iterations/r1-supplement-partial.json) |
| R2 | 1496.97931 | [R2 独立运行四档解码](observability/iterations/r2-archived-native.json) |
| R2 | 1505.19014 | [R2 · 复测 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r2-supplement-a99baadb.json) |
| R3 | — | [构建整个四层cooperative step；数学PASS但原协议短筛未晋级](observability/iterations/r3-cooperative-step-not-promoted.json) |
| R4 | — | [R4 · Graph 状态核验](observability/iterations/r4-supplement-partial.json) |
| R5 | 1390.94156 | [每warp共享softmax指数纠正旧状态缩放后原检PASS，但全四档负收益](observability/iterations/r5-negative-softmax-complete.json) |
| R6 | 1498.92800 | [FFN gate/up共享激活读与成对归约：原检PASS，总分基本持平未晋级](observability/iterations/r6-gateup-shared-activation-full.json) |
| R7 | — | [R7 · 仅有候选源码 · r7](observability/iterations/r7-supplement-source.json) |
| R8 | — | [注意力均衡分片原检PASS，但发现自有R8宣读器重复计时污染，禁止按高值晋级](observability/iterations/r8-partition-validation-and-timing-contamination.json) |
| R9 | 1703.14581 | [R9同一份候选完成原始完整check，并顺序完成原四shape独立测频](observability/iterations/r9-independent-original-regrade.json) |
| R10 | 1529.92219 | [R10 · fused entry · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r10-supplement-8aa5c45f.json) |
| R11 | 1719.51491 | [R11现行双Q半warp独立K/V映射：真实编译原check PASS，完成原四shape](observability/iterations/r11-original-halfwarp-validation-20261211.json) |
| R12 | 1743.70723 | [入口融合叠加自适应均衡K/V分片：原检PASS，in-run原四shape完整测得0.0349](observability/iterations/r12-original-four-shape-pass.json) |
| R13 | — | [R13 · 仅有候选源码 · r13](observability/iterations/r13-supplement-source.json) |
| R14 | 1756.05798 | [R14 合并入口并拆分查询](observability/iterations/r14-archived-native.json) |
| R14 | 1740.30252 | [R14 · ABBA A1 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r14-supplement-a23cd5ff.json) |
| R14 | 1737.48536 | [R14 · ABBA A2 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r14-supplement-fe4b662a.json) |
| R15 | — | [R15 · seed42 数值修复与原检报告](observability/iterations/r15-supplement-partial.json) |
| R16 | 1753.58628 | [R16 C++ 主机批循环调度与全量实测](observability/iterations/r16-cpp-host-batch-v1.json) |
| R16 | — | [R16直接使用CUDA Graph执行节点参数更新；短验零点误差，官方验证受GPU独占阻塞](observability/iterations/r16-direct-node-partial-in-run.json) |
| R16 | 1680.29409 | [R16图执行节点K/V参数更新：原生全验通过，峰值分数0.0336，in-run不晋级](observability/iterations/r16-original-pass-five-trials.json) |
| R16 | 1752.76523 | [R16 · 复测 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r16-supplement-104d5014.json) |
| R17 | 1747.33159 | [R17 主机循环候选](observability/iterations/r17-archived-native.json) |
| R18 | 1762.15084 | [R18 按 warp 合并注意力结果](observability/iterations/r18-archived-native.json) |
| R18 | 1755.22112 | [R18 · 共享激活读取 · 四档测量](observability/iterations/r18-alternate-measurement.json) |
| R18 | 1742.81686 | [R18 · ABBA B2 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r18-supplement-5f52c778.json) |
| R18 | 1761.34820 | [R18 · ABBA B1 · 四档解码吞吐几何均值 · tok/s/GPU ↑](observability/iterations/r18-supplement-f2911b8a.json) |
| R19 | 1782.24297 | [R19 合并入口与固定归约](observability/iterations/r19-archived-native.json) |
| R19 | — | [R19 · QKV 半 warp · 仅前三档](observability/iterations/r19-alternate-measurement.json) |
| R20 | — | [R20 · 双累加器初版 · 仅前三档](observability/iterations/r20-alternate-measurement.json) |
| R20 | — | [R20 · 双累加器，仅有前三档输出](observability/iterations/r20-supplement-partial.json) |
| R21 | 1784.41187 | [R21 两个1024维RMS改为128线程八维ILP：原检PASS，净几何差约持平](observability/iterations/r21-norm-block-workload-v1.json) |
| R22 | 1780.13942 | [R22 narrow FP32 paired dot tree: original PASS and full benchmark, slight net negative in-run](observability/iterations/r22-pairdot-immutable-v1.json) |
| R23 | — | [R23 · 共享行读取，仅有前三档输出](observability/iterations/r23-supplement-partial.json) |
| R24 | 1798.62729 | [R24两处GQA在线softmax expf改__expf：原整检PASS，单轮geo 1798.63 tok/s](observability/iterations/r24-fast-gqa-exp-v1-rc0.json) |
| R25 | 1788.91197 | [R25 双累加器分拆点积](observability/iterations/r25-archived-native.json) |
| R26 | 1791.49290 | [R26 共享输出投影数据](observability/iterations/r26-archived-native.json) |
| R27 | 1796.79320 | [R27 查询内部切片](observability/iterations/r27-archived-native.json) |
| R28 | 1722.14422 | [R28 标量广播替代重复读取](observability/iterations/r28-archived-native.json) |

备份来源目录为 `dsh_kimi31pro_megaqwen-decode`。目录按本次归档统一命名。候选编号以 ID 的 R 编号为准，原始 round 字段保留记录顺序。未晋级、局部测试和未完成的尝试可在轮次详情查阅。历史框架变更编号单独保留，未将旧框架实现视为当前仓库已验证的功能。

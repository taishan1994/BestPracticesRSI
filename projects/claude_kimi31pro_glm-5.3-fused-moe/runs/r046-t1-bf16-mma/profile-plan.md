# R046 闭环所需的额外分kernel诊断

H18正式结果已经固定：18/18通过、5/5同频，MMA 0.368640006ms，C010 0.429055989ms。
相对门限0.859188580≤0.90通过；绝对门限0.368640006>0.350失败，缺0.018640006ms。
这里不修改此决策，也不启动C011。

## 测量范围与不可推断项

- 通过同一个 `t1_packed_mma_probe-probe-v1.cu` source hash与已有v3 `.so`复用实际kernel。
- seed2026、动态真实router输入、同一C010 packing来源的BF16 fragments。
- 先做一次C010输出guard和10次probe预热；之后cudaProfilerStart圈定10次带NVTX的完整forward。
- 每次profile调用前都执行128MiB flush，完整三次W1/W2/combine保持同一stream依赖；不含
  packed construction、模型初始化、reference/C010参考和数值校验kernel。
- NSYS只做GPU活动/kernel-duration诊断，保留原始trace和kernel表。它不是官方六shape，
  也不代替已经封存的150 sample/5同频配对，不能将profile内部时间组成未经配对的Median当分数。
- NCU metric query实际返回ERR_NVGPUCTRPERM，当前用户没有counter权限；退出码0不代表查到了指标。
  不能给出DRAM bytes、cache hit、stall百分比、occupancy利用率或MFU实测值。无需也不会绕过系统限制。
- 若NSYS正常，按kernel类型列明调用数/时间分布，再区分W1、W2和combine；就整体频率和launch/
  输出allocation剩余差额保持unknown。不使用profiler默认锁钟做新的收益断言。
- 若无权限或采集失败，只登记工具失败与code/static evidence，不编造profile或瓶颈百分比。

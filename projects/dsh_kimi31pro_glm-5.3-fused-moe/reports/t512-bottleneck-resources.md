# T=512 的实际热点与资源边界（2026-12-11）

R7 经原始全矩阵 `check.py` PASS 后才采集 profiling，当前源文件 sha 为
`586222bdc920cd1e0a9b1acbfe1711634022c49fd9ace6956a7dbbd35e9991f7`。
`profile_large.py` 逐段标注，不改变 reference 公式。单计量的
`profile-large.json` 五次采样结果中有：

| 子阶段 | 五次合计 CUDA us | 单次约 ms |
| --- | ---: | ---: |
| gate/up grouped GEMM | 5871.65 | 1.174 |
| down grouped GEMM | 2959.55 | 0.592 |
| weighted-scatter kernel | 171.48 | 0.034 |
| route metadata/cuda 片段 | 940.97 | 0.188 |
| shared+merge | 36.03 | 0.007 |

## 选择与下一步

- 最主要的工作地在分组 GEMM **形状、padding、每组表的读取/驻留**；不是继续优化仅约34µs的 weighted-scatter。
- 现有 bucket 使用全部 active expert 的最大路由数到16的倍数，因而较小形状可能为极端
  hot expert 付出对其他专家的 padding GEMM 代价。可测试实际 per-expert lane 粒度，但应接受自
  同样 state 与计时协议的淘汰门。
- gate/up 与 down 中间写回同样会占用显存和L2带宽，可探索**保留累加器/融合epilogue**；不能简单
  消除真实必须执行的 GEMM 或声称把误算的操作滤掉也算优化。
- 目标卡真实资源：188 SM；每 block 默认 shared memory 49152 B，opt-in约101376 B，每 SM
  约102400 B；L2=134217728 B。不能随手使用 16*4096*2=128KiB/块的输入缓冲。
- tensor-core 候选需要保存实际指令、资源占用与原生 score，不能用 WMMA 名称或增加寄存器
  压力来替代端到端收益。当前尚未实现完整 novel tensor-core group kernel。

以上诊断沿用 [Tensor-instruction resource audit](../../knowledge/methodologies/tensor-instruction-resource-audit.md)
的条件，未导入其他榜单模型 trace。

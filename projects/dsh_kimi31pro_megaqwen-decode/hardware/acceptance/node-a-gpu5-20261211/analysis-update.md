# 硬件报告更新与baseline关系

GPU5的合法model正式数据 baseline已由原 complete check PASS（2026-12-11 13:27:06 +08:00）。这不是相对GPU0任何旧实验的速度，也与它的可用性无关。

设备物理5绑定在 Docker `device=5`，容器观测量 ordinal0，不再设NVIDIA_VISIBLE_DEVICES=5 在仅暴露one GPU里 re-index。SM120，188SM，128MiB L2，PCIe5×16，600W，NUMA1 CPU 32–63/96–127（cpuset写32–63 subset/ membind1）。

验收**只做只读盘点与设备探针证明**，标称HBM1.8TB/s是问题设定常用分母，不等同RAM实测，且尚没有full-loadHBM/PCIe/GEMM tempo plateaus。真正比较开始时需交付同卡loadedample block timings,先 A/A保证波动边界，然后修改一个因素+独立配对复验。

强制克重基线点不是第一名的trace。该任务没有使用其他模型的优化trace结果、solution.archive or profile。公开基准题目sota仓库只用于合法阅读source baseline，与本项目所改状态流/随机生成/DSA binding 分开。
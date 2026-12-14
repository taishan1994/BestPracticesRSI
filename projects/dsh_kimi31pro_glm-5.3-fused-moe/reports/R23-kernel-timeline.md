# R23：T512 kernel timeline 证据边界

## 已实际读取的资料

- [profile-swiglu-ncu.log](../runs/r23/profile-swiglu-ncu.log)：原记录包含 `R23_PROFILE_FORWARD_COMPLETE (512, 4096) torch.bfloat16`，并在同次NCU输出中报告 `ERR_NVGPUCTRPERM`。这意味着当前资料不能证明SM/DRAM利用率、指令吞吐或高级硬件计数器值。
- [profile_r23_one.py](../tools/profile_r23_one.py)（只读取配方，没有再次运行）：加载 `/kb/work/r23/solution.py` 和当前 `/kb/work/reference_dev_9981.pt`，令`reference.T=512`、`torch.manual_seed(42)`并从当前输入生成路由，完成一次真实forward；末尾`synchronize`只保证设备完成，不是正式计分。
- [benchmark.log](../runs/r23/benchmark.log)：同一包的独立原生T512结果是 **9.210400ms、25.181 TFLOPS、peak_fraction=0.0504**；全部六形状几何均值是 **8.53%**，`RESULT: OK`。[check-pass.log](../runs/r23/check-pass.log)记载原完整检查 `PASS` 与wrapper SHA `ceab2f523103e5c536fd910edfa5911456ee158fa83b6ba9a2437ba5bc2aadd5`。
- [配对原始记录](../runs/r23/paired.json)：三组双方首末SM/MEM一致的R22→R23完整forward采样保留在原始JSON，另有1条拒绝样本；该配对协议不等于已锁频。

## 未获验证的 timeline 与计数器

本次没有本地 `runs/r23/t512_timeline.sqlite` 或 `runs/r23/t512-timeline-stats.log`。尝试用现有 `tools/remote.py` 做只读路径查找时，SSH返回 `Authentication failed`；没有成功获得远端trace或统计日志。

因此，本报告**不把未获原始文件核验的 kernel duration、aggregate duration、nsys/SQLite路径或 kernel invocation count写成已见实测结果**。也不能从原生T512总forward时间倒推出单个Grouped GEMM、SwiGLU或scatter时间。NCU权限限制仅按上述真实日志呈现，**不填造SM%、DRAM%或occupancy**。

## 原始显示精度核验

本次只读审计还把日志`variant_end...ms=...`的六位原生时间与逐shape日志`peak_fraction`的完整显示列表核对一致，并复算后四个已显示小数的shape fraction几何均值，得到约8.5472%；这与原日志全局打印并四舍五入的`peak_fraction=0.0853`所属内部精度不同，不能拿它倒写为8.55%，也不能修改原始全局结果。官方展示值与README/轨迹仍严格按原benchmark的**8.53%**保留，不要求用已被日志独自舍入的fraction恢复其真正内部几何均值。

## 本轮同步的用途

这份记录补充的是当前R23的材料清单与不可证实边界，不产生新GPU分数、不替换独立原生8.53%的证据。R23当前有效代码的wrapper/helper SHA及其完整原始成绩，继续以 [R23-valid-result.md](R23-valid-result.md) 与实际日志为准。若后续获得原timeline文件，应在新证据下登记逐kernel duration、采样方式和真实trace路径，而不是把这轮补记当作已读取远端数据。

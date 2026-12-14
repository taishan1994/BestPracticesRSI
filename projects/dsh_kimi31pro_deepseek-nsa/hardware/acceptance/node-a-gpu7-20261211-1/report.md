# 单卡 NSA 验收报告（GPU7 物理UUID）

- 节点：`[private-host]` / hostname node-a，2026-12-11 04:17:55–04:19:55 UTC。
- 范围：仅物理 GPU7，UUID `GPU-41827f44-...`（请使用完整本地 gpu UUID map 为准：GPU-41827e29Ffde not bind this short）. 
- 评估口径：KernelBench 声明 RTX PRO 6000 DRAM=1800 GB/s、BF16 dense=500 TFLOP/s，而不是把厂商稀疏峰值或某服务token当作目标实测。
- 软件：PyTorch2.11 nv26.03 image +CUDA13.2；驱动615.71.09；188SM/2430maxSM/600W；真实负载SM约2422MHz。
- 单卡无进程后先host mask查UUID/computepid，不能从容器ordinal0推断物理GPU编号。

## 结果

| 项目 | 重复/实测 | 公开声明 | 判定 |
| --- | --- | --- | --- |
| GPU/显存/PCIe | 1xRTX PRO6000 Blackwell,97887MiB,PCIe5x16（空载P8显示Gen1,负载Gen5） | 197...0? already 97887ifb1670???`97887MiB`;2 | 规格身份匹配；PCIe负载检查通过 |
| 本地D2D 512MiB | 9个测量1462.174–1462.888，median1462.751GB/s读+写sum | 1800GB/s | 81.26%，项目快运力足够，记录在案并非任务是globalcopy |
| BF16 GEMM | 3size、3repeat，median398.499TF/s，最大401.099，至少三轮 | 500TF/s | 79.70%；dense峰值对照不等于kernel最高期望 |
| FP16 dense GEMM | median388.388TF/s | 500TF/s | 77.68% dense |
| FP32 GEMM | median73.756TF/s(TF32禁用) | deck FP32=125TF/s | 59% declaredSIMT,不用于bf16MTC efficiency |
| H2D/D2H512MiB | median55.510/57.285GB/s | Gen5x16单方向理论63GB/s | 方向合并，初始化/前驱工作而非正式NSA计时 |
| 网络/NCCL/P2P | 未测，单GPU自己的qkv/attention不需要通信 | N/A | 不适用，不作为本任务必测 |
| ECC/remap | ECC enabled,pending no,uncorrectable==0,SRAM等原始结果请宿主机获取 | 命令报告，不做清空状态 | 初始盘点；正式负载无异常退出 |

## 频率一致与注意事项

温度最终68C、power229.66W、SM2422MHz / memory12481MHz，end throttle reason0代表当前没有active cap条件；开始空闲180MHz/405MHz不能用于打分。原始每轮实际 `isolated-telemetry.csv` 已取maxSM/potential physically同clock policy,no root changes.

GPU7 曾报100%利用率/0MiB但实跑CUDA成功，空闲为0%；无外来compute PID，为不能仅以该采样 busy 拒绝作业提供证据。使用 host UUID guard 比 `utilization<=5%` 更合理，每次正式计数另存同GPU进程pre后。

本报告的1.46TB/s不是官方已确认榜单环境等价证明，只代表本机 相同SKU measured acceptance。结论：项目需要本卡HBM/PCIe/BF16已有实测、频率/设备控制满足优化测量要求；不把任何未测网络或通用峰值证明冒充全栈验收。

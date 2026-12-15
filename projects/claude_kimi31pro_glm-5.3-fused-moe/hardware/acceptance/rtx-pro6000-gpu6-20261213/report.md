# RTX PRO 6000 GPU6 硬件验收

日期：2026-12-13 UTC。按用户最新指定，本项目所有候选实验固定使用物理 GPU6；物理 GPU5 的历史记录不属于本设备的性能证据。

## 设备与范围

- 型号：NVIDIA RTX PRO 6000 Blackwell Server Edition，97887 MiB，188 SM。
- UUID：`GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`；PCIe BDF `00000000:CD:00.0`。
- 预检时 GPU6 为 0% 利用率、0 MiB 已用显存，无可见计算进程。验收脚本在导入 torch 前按此 UUID 设置可见设备，实际只测试 nvidia-smi 索引 6（进程内 CUDA ordinal 0）。
- 单卡 BF16 算子任务；NCCL、NVLink、RDMA 与多卡 P2P 不适用，未测试。其余 GPU 只盘点，不用于候选测试。

## 三轮实测

固定命令（每轮独立进程）：

```bash
python3 skills/gpu-hardware-acceptance/scripts/gpu_acceptance.py \
  --bench --gpus 6 --mib 512 --iters 50 --matrix 8192 \
  --expect-count 8 \
  --expect-model 'NVIDIA RTX PRO 6000 Blackwell Server Edition' \
  --min-vram-mib 90000 \
  --output projects/claude_kimi31pro_GLM-5.3-Fused-MoE/hardware/reports/rtx-pro6000-gpu6-bench-r<轮次>.json
```

| 指标 | R1 | R2 | R3 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 512 MiB 显存复制，双向合计 GB/s | 1461.975 | 1462.086 | 1462.394 | 通过；三轮稳定，供成本模型使用 |
| PCIe H2D GB/s | 54.971 | 55.511 | 55.507 | 通过；相对本机一致基线，非官方规格验收 |
| PCIe D2H GB/s | 57.286 | 57.285 | 57.287 | 通过；相对本机一致基线，非官方规格验收 |
| FP32 GEMM，无 TF32，TFLOP/s | 77.122 | 76.671 | 76.306 | 通过数值有限性与稳定性检查 |
| FP16 GEMM，TFLOP/s | 401.974 | 399.450 | 397.546 | 通过数值有限性与稳定性检查 |
| BF16 GEMM，TFLOP/s | 413.246 | 410.380 | 409.015 | 通过数值有限性与稳定性检查 |
| 型号 / 显存 / PCIe 盘点 | 97887 MiB | 97887 MiB | 97887 MiB | 通过；宽度 x16，空闲 Gen1、负载后 Gen5 |

三个 JSON 均为 `status=MEASURED`、`issues=[]`，没有脚本内部错误。这里的“通过”表示满足本项目的设备身份、可运行性和重复稳定性放行条件，不表示所有项目声明达到厂商理论峰值。

## 时钟与遥测

- 验收期间每秒记录 GPU6 的 SM/memory 时钟、时钟事件原因、温度、功耗、利用率与显存，见 `telemetry.log`。共 36 个样本，覆盖 04:34:09–04:34:46 UTC。
- SM 时钟 180–2422 MHz，中位数 2272 MHz；memory 时钟 405–12481 MHz，中位数 12481 MHz；温度 38–65°C；功耗 35.52–608.53 W。范围包含启动/退出空闲样本，不能当成每个 GEMM 的窗内均值。
- `clocks_event_reasons.active` 出现 `0x0`、`0x1`、`0x4`、`0x400`，确认会动态调频。没有在任何计时中人为修改时钟。已有同节点日志 `runs/common/clocks-capability.log` 保存时钟管理 NoPermission；GPU6 的正式候选比较仍采用同一实际时钟档、相等预热与至少三轮交错 A/B，无双侧一致证据则标为不确定。
- 本报告不把动态频率标为硬件异常，也不宣称完成固定频率验收。目标 SM 2415 MHz / memory 12481 MHz 仅是协议目标；若无法锁定，保留实际采样。

## 放行结论与证据

本项目的设备身份、显存、单卡数值执行、显存复制和 BF16 GEMM 必测项均可放行。正式性能主张另受全 shape 正确性、原始评分程序、同频配对与重复门禁约束。

- [预检](preflight.log)
- [验收命令](benchmark.log)
- [逐秒遥测](telemetry.log)
- [结构化硬件报告](../../reports/rtx-pro6000-gpu6-20261213-summary.json)：原值接入 Dashboard；当前工具未记录预热/稳态秒数，只有单一 512 MiB / 8192³ 尺寸，故缺多档负载扫描与平台证据，不能标为满载材料齐全。
- [R1 原始日志](benchmark-r1.log)、[R1 JSON](raw-r1.json)
- [R2 原始日志](benchmark-r2.log)、[R2 JSON](raw-r2.json)
- [R3 原始日志](benchmark-r3.log)、[R3 JSON](raw-r3.json)

复测需先检查 GPU6 空闲并使用同一 UUID；不得在 CUDA 进程内再次用可见 ordinal 6 选卡。

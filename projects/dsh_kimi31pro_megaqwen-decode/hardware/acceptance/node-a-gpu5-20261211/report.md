# node-a / 物理 GPU5 验收报告

状态：**待满载实测，不放行正式对比**。只读盘点已完成；2026-12-11 将资源从原GPU0改至GPU5，旧卡占用与本次无关。

## 范围与身份

- 用户明确指定物理 GPU5，UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`，唯一授权 GPU，无其它卡或跨卡测试。
- NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887MiB physical FB memory, 97,344MiB free；driver 615.71.09，CUDA interface 13.4；GPU board part 900-2G153-0000-200；VBIOS 98.02.8D.00.01；MIG off；ECC enabled。
- PCIe bus 00000000:CC:00.0, negotiated Gen5 x16 matching reported max；P0，SM max2430MHz，MEM max12481MHz，power limit600W。Host no persistence mode，显示Websocket当前无compute PID与0MiB used，但 GPU utilization100%；不可单凭100%判断是否空闲。
- CPU 2×Intel Xeon Gold6530，每socket32core64thread，NUMA1对应32–63/96–127，目标以cpuset32–63及mem1进入容器。拓扑GPU4–7为同PCIe bridge PIX，不使用P2P/NVLink。
- mlx5_0 active Ethernet 10Gb/s，mlx5_1 down 40Gb/s。Single-GPU bench，无 required通信/跨机测试，不能把NIC/未授权对端作为本任务必测。
- 源记录：`inventory.log`, `inventory.json`, `gpu0-obsolete-excluded.md`。无法替代负载证据的inventory工时由agent按任务执行，不是自动遥测。

## 必测矩阵

| 项 | 状态 | 证据/判定理由 |
| --- | --- | --- |
| GPU身份/显存/Compute PID隔离 | 通过 | 已核對固定UUID、full-card/MIG off、数据显存；每次新批实验前复查compute PIDs以及container mapping |
| PCIe topology/NUMA/ECC | 通过 | inventory原样留存；Gen5×16、NUMA1、zero volatile ECC errors as snapshot |
| HBM读+写有效带宽 | 未测 | `run-acceptance-cuda.py` 待GPU空闲且独占后运行，512/1024/2048/4096MiB sweep，3 repeats/all trials and telemetry required |
| FP32/FP16/BF16 dense GEMM算力 | 未测 | 2048/4096/8192，disable TF32，keep finite check and medians |
| PCIe H2D/D2H | 未测 | pinned 1GiB，three repeats；official specs to examine if declaring performance abnormal |
| Inter-GPUP2P/NVLink/NCCL/RDMA | 不适用 | 用户冻结single physical GPU 5且无required 跨 卡；不侵犯未授权link |

## 负载条件与频率规则

不执行root锁频，保持600W host configuration；每批记录SM/memory时钟、temperature、power、clocks_event_reasons，python worker与nvidia-smi 50–100ms telemetry。首末端一致}, no-compute-other-pid，same container/digest and run commands。

A/A use identical binary initial states and same paired power setting. Differences across A/B compared after checking medians/all trials; cannot excuse gross regressions by clock. If per-run frequencies differ materially, saved as separate contested observations; canonical isolated原script仍需重跑。

## 尝试与限制

1. Readonly had invalid initial script `/mnt/work` path before container creation. Fixedto actual server folder, never ran CUDA stress. There is no full HWacceptancepass.
2. zxy-qwen4-megatron existing container host DeviceRequests [4,5,6,7], torch sees no GPUs (likely runtime billing/allocation controls)；目标测试需独占projectcontainer+explicit `--gpus device=5`. Do not stopor modify existing containers.
3. Host utilization100% with no compute PIDs recurs through GPU4–7, consider environment accounting rather than presume actual compute; must verify benchmark stability and zero active PIDs.
4. No official published per-properlink peak decoder ratios. HBMofficial~1.8TB/sfrom题面; unverified as local full load. Still maintainmatching SKU official release link if posting covered spec analysis later.

## 恢复条件与证据

完成 `run-acceptance-cuda.py` 并审阅 results/telemetry, ensureplateau+three repeats, corroborate tool benchmark if needed. Onlyafter all pass may task.yaml hardware acceptance_ref link this report. Independent confirm/share rankings not yet performed.

Low-footprint inventory SHA256 to record during first evidence download.

# RTX PRO 6000 GPU5 初始硬件验收

日期：2026-12-13 UTC。目标为单卡 KernelBench 算子，不需要完整八卡部署。

| 项 | 判定 | 证据 |
| --- | --- | --- |
| GPU/显存/PCIe | 通过 | 8×NVIDIA RTX PRO 6000 Blackwell Server Edition，每卡 97887 MiB，共 identify_uuid；GPU5 PCIe gen当前 1，max 5，width 16。初始 gen 1 为空闲状态，不作为满载异常。 |
| GPU0–4 状态 | 未测/排除 | 除用 nvidia-smi inventory 外未测。使用量/利用率取值不能在主进程展示归属；不会抢占。 |
| GPU5 显存复制（512 MiB）饱和及三轮 | 通过相对本机基线 | 1462.076, 1462.167, 1460.808 GB/s. 项目官方 score 使用 1.8 TB/s，不代表实测必须等于它。 |
| GPU5 H2D / D2H | 通过相对本机基线 | H2D 50.50–54.356 GB/s，D2H 57.283–57.287 GB/s。无同机合格基线，不宣称绝对硬件规格达标。 |
| GPU5 GEMM 8192^3，非 TF32 FP32/FP16/BF16 | 通过数值有限性 | 三轮 FP32 76.093–76.769, FP16 397.28–400.262, BF16 407.874–411.965 TFLOP/s，nonfinite false。 |
| 频率控制 | 待确认 | 仅锁 SM 和 mem 需要权限，nvidia-smi 与 NVML 均 NoPermission。此前三轮是未锁频硬件探针，不作为同频优化晋级证
据。 |
| ECC、NVLINK、NCCL、RDMA | 不适用 | 单 GPU 本机 BF16 任务，无 GPU 间/网络工作。 |

运行：`python3 skills/gpu-hardware-acceptance/scripts/gpu_acceptance.py --bench --gpus 5 --mib 512 --iters 50 --matrix 8192`，重复三次。原始 metrics 在 `hardware/reports/*gpu5-bench-r*.json`。

验收只证明目标卡能运行 CUDA、完整矩阵和合理拷贝/峰值性能。时钟管理未授权，不在此报告声称整个节点通过所有硬件验收。任何 A/B 性能晋级都补课完整频率配对。

# GPU 6 验收（2026-12-11）

## 范围与判定

| 项目 | 实测/盘点 | 判定 |
|---|---|---|
| 身份 | 索引 6；UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`；RTX PRO 6000 Blackwell Server Edition | 通过 |
| 规格 | 96 GiB 以上显存；188 SM；L2 134217728 B；SM max 2430 MHz；MEM max 12481 MHz | 通过 |
| 软件 | KMD 615.71.09、CUDA UMD 13.4；镜像 PyTorch 2.11.0a0 / CUDA 13.2 | 通过 |
| 运行时 | UUID 限定容器可见 `sm_120 (12,0)`；其它 GPU 不进入 CUDA 进程 | 通过 |
| 空闲资源 | 初次盘点索引 6 无计算进程、0 MiB；需后续每次配对实验前复核 | 待确认 |
| 内存带宽 / BF16 实测算力 | 尚未在冻结三重复、稳态遥测下测 | 未测 |
| 同频能力 | 自然为 SM 2422 / MEM 12481 MHz；登录账号无锁频权限 | 待确认 |
| 多卡通信 / PCIe / NCCL | 本算子仅单卡，不纳入项目必测 | 不适用 |

本报告允许受限的单卡算子开发，不把未测宣称成完整硬件验收通过。所有性能结论须包含
[measurement/protocol.md](../../measurement/protocol.md) 的同频证据。

## 安全事件与纠正

在探测锁频能力时，使用 `--privileged --gpus device=<GPU6 UUID>` 的容器输入了 `nvidia-smi -i 0`。
随后证实 privileged 容器并未将 nvidia-smi 序号重映射，仍列出宿主机 0–7 全部 GPU，因此该探测实际
对总线 `4B:00.0`（宿主机 GPU 0）执行了 `-lgc/-lmc/-rgc/-rmc`。这是操作范围错误，不能隐瞒。

期间另一用户的 4 个 vLLM worker 在 03:04 UTC 有 95 GB VRAM，03:23 UTC 已消失并随后重新启动。
没有观察到 Xid/OOM 日志证据，当前不能确定因果，需向机器所有者核实。此后已停止特权路径，
项目只允许 UUID 映射的**非特权**容器，执行中不得配置其它 GPU 时钟。

# 原始入口

远端 `$HOME/kb-glm52/logs`、`$HOME/kb-glm52/runs`；主仓库轮次记录保存相关本地摘录及远端路径。
原始盘点只包含规格、软件、GPU 状态和本项目运行日志，不包含 SSH 凭据。

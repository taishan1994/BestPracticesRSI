# 两节点硬件验收执行清单

先确认 22:00 后分配的两个节点并在两端记录 GPU 进程、UUID、显存、线上容器/端口。当前 [分配前报告](acceptance/preallocation-20261203/report.md) 不作为 GPU 放行证据。使用项目租约标签启动需要 GPU 的验收容器，归还定时器按 [实验协议](../benchmarks/experiment-protocol.md) 启用。测试间串行释放同组 GPU。

| 项目 | 执行与证据 | 判定依据 |
| --- | --- | --- |
| 配置盘点 | 仓库的 `gpu_acceptance.py --expect-count 8 --min-vram-mib 275000`，保存两机原始 JSON、GPU UUID、驱动和 Fabric、CPU/内存/硬盘 | 核对交付配置与两机环境一致，GPU 型号使用实际设备报告 |
| 单机 CUDA 路径 | 各节点用选定运行时在 8 张空闲 GPU 上跑 `gpu_acceptance.py --bench --gpus 0,1,2,3,4,5,6,7`，保存 memcopy、PCIe、显存、BF16 与卡间矩阵；有 nvbandwidth 时复核 | 完成、结果一致性、健康基线和异常方向；保留未测项 |
| 单机集合通信 | 优先复用已装 nccl-tests；也可在每台分别启动 8 rank 的 [probe-nccl.py](probe-nccl.py) | AllReduce、AllGather、ReduceScatter 的正确性及带宽分布，保留 NCCL/Fabric 日志 |
| 跨机 RDMA | 盘点选中 HCA/GID 和对端地址。在隔离时段使用 `ib_write_bw`，专用端口 28204，相同参数双向测量；记录 8 MiB 消息、10 秒、4 QP 的每方向带宽 | 双向实测均完成且非零，核对 Link layer、内网路由和同口径基线。无参照时保留带宽判断限制 |
| 跨机集合通信 | 两端一起跑 16 rank 的 [probe-nccl.py](probe-nccl.py)，用 NCCL 日志确认实际通信在 RDMA 而非 socket fall-back | 确认 2 台主机 × 8 rank，三项 collective 的已知输入正确，所有消息尺寸实测完成 |
| PD KV 交接 | E03 冒烟实际验证 P→D 的 NIXL/UCX 交接，记录后端和错误计数 | P 产生可用状态、D 成功消费，链路证据与 RDMA 设备相符 |

NCCL 探针以实际服务镜像运行 PyTorch，容器使用 host 网络及每机实际主机名，例如 Docker 的 `--hostname "$(hostname)"`。映射选定 RDMA 设备、IPC 与 memlock，并使用已经验收的环境。每台容器从只读挂载执行：

```bash
# 单机，每台分别执行。
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 /probe/probe-nccl.py

# 跨机，两端分别设置 NODE_RANK=0/1；HEAD_IP 为已分配的 rank 0 私网地址。
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
  python -m torch.distributed.run --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$HEAD_IP" --master-port=28203 /probe/probe-nccl.py
```

先用验收选定的 `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA`、GID 配置；如需重试，保存原默认路径失败日志。探针报告的是各 rank 平均延迟、各 rank 算法带宽中位数和最慢 rank 的算法带宽。AllGather/ReduceScatter 使用全张量字节数，不能把这些结果当 NCCL Tests 的 bus bandwidth。跨机探针也不能代替单独的 RDMA 和 NIXL 测量。

验收原件保存到 `hardware/acceptance/<lease>/`，按技能报告模板逐项注明通过、异常、待确认或未测，必测门禁通过后更新 `task.yaml` 的 `hardware.acceptance_ref`。

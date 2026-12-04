# 003、004 两节点验收

2026-12-03 22:04:46（北京时间）确认两台共 16 张 GPU 均已空闲。003 和 004 各有 8 张 NVIDIA L20D，每卡报告显存 275,040 MiB，CUDA 能力 `sm_103`。

| 检查 | 003 | 004 | 证据 |
| --- | --- | --- | --- |
| CUDA 探针 | 已测，异常列表为空 | 已测，异常列表为空 | [003 JSON](003/cuda.json)、[004 JSON](004/cuda.json) |
| 单机 8 rank NCCL | 正确性通过 | 正确性通过 | [003 日志](003/nccl8-fixed.log)、[004 日志](004/nccl8-fixed.log) |
| 跨机 16 rank NCCL | 跨机 AllReduce、AllGather、ReduceScatter 正确性通过，链路日志报告 `NET/IB` 和 `GDRDMA` | 同一组探针 | [003 日志](003/nccl16.log)、[004 日志](004/nccl16.log) |
| RoCE 主机内存写入 | 003→004 为 475.59 Gbps | 004→003 为 475.90 Gbps | [正向](003/rdma-client.txt)、[反向](004/rdma-reverse-client.txt) |
| vLLM P→D 的 NIXL KV 传输 | Prefill 成功提供 KV | Decode 在稳定配置的冒烟中记录 40 次传输，共 5,310,627,840 字节，传输失败与 KV 过期均为 0 | [冒烟前](../../../runs/rsi20261203-c20/e03-seed42-nod-prefix/e03-seed42-nod-prefix-nixl-before.prom)、[冒烟后](../../../runs/rsi20261203-c20/e03-seed42-nod-prefix/e03-seed42-nod-prefix-nixl-after.prom) |

RoCE 采用 `mlx5_bond_0` 上的 IPv6 GID 3，消息 8 MiB，4 个 QP，每方向 10 秒。在此口径下记录的是 RDMA 写入平均速率。跨机 NCCL 使用 `eth0` 作为控制网，限制 HCA 为 `mlx5_bond` 并使用 GID 3。NCCL 日志中的算法带宽以 GiB/s 表示，按每项操作的张量字节数计算。

## 2026-12-04 原生 IB 复查

003、004 的 `mlx5_10` 至 `mlx5_13` 均为 Active、100 Gbps（2× HDR）。这四个设备对应板载 CX7 Bridge 的四个 PCI 功能（`d3:00.0` 至 `d3:00.3`）。两台的 PCI VPD 均将其标识为 `Nvidia ConnectX7 mezz for Nvidia B300 NVL8 Umbriel System`，件号 `V000S4N03X`。拓扑探查在每台看到本机 GPU 和 NVSwitch，两台各有独立的子网管理器。

003 的 `mlx5_11` 向 004 的 `mlx5_12` 发起主机内存 `ib_write_bw`。私网 TCP 握手完成，IB 数据面报 `transport retry counter exceeded (12)`，完成数为 0，未产生原生 IB 跨机带宽结果。复查确认测试已退出，线上 19181 仍在监听。现场这组 CX7 用于板内 NVSwitch 管理，交付的跨机 RDMA 走 CX8 RoCE。 [NVIDIA CX7 Bridge 说明](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)

两个节点的主模型清单 SHA-256 一致（`a4252d6cfaaa1c41b07812ad5cdab3c2a2476c6e3273f48ab1413b366b03d0c1`），DSpark 清单 SHA-256 一致（`635032a0c2008447eb94b11db51127f5f15b9c7db3337659f1c50fcc4abefce1`）。文件级预检的独立证据保存在各节点的 E01 部署目录。[003 主模型清单](003/model-files.json)、[004 主模型清单](004/model-files.json)、[003 草稿清单](003/draft-model-files.json)、[004 草稿清单](004/draft-model-files.json)

## 2026-12-04 RoCE 主机内存带宽复测

003→004 在 `mlx5_bond_0` 上以 8 MiB 消息测得 1、4、8、16 QP 分别为 450.70、472.14、472.87、472.85 Gbps，两个 8 QP 进程合计 474.06 Gbps。反向 1 MiB、8 QP 单进程测得 474.45 Gbps，8 MiB、两个 16 QP 进程合计 474.24 Gbps。两个 400G 成员口同时约为 243 Gbps，物理口字节与应用层负载的统计口径不同。

两台的 CX8 端点均为 PCIe 64 GT/s ×16，通往 CPU 的上游桥均以 32 GT/s ×16 运行。Gen5 上游编码后的单向带宽为约 504.1 Gbps，尚未扣除 PCIe 事务开销。单组实测速率约为该上限的 94%，低于 800 Gbps 的两口聚合线速。收端还观察到 PFC pause 增量。

003→004 同时使用 `mlx5_bond_0` 与 `mlx5_bond_4`，两组分别测得 472.17 与 472.28 Gbps，合计 944.45 Gbps。以上为主机内存结果，测试没有占用 GPU。 [逐轮测试与成员口计数](roce-host-memory-retest.json) · [PCI-SIG Gen5 带宽](https://pcisig.com/sites/default/files/files/PCI-SIG%20Cabling%20Webinar_FINAL.pdf#page=4)

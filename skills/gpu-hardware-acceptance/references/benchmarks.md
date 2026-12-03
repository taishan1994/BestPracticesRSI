# 测试与判定手册

## 只读盘点

在 Linux 节点运行 Skill 随附的脚本，默认使用 Python 3 与 `nvidia-smi`。

```bash
python3 gpu_acceptance.py --output inventory.json
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
nvidia-smi -q
nvidia-smi topo -m
rdma link show
numactl --hardware
```

- GPU 数量、型号和每卡显存容量可以用脚本的 `--expect-count`、`--expect-model`、`--min-vram-mib` 按交付预期检查。保留驱动的 MiB 和规格原单位，容量盘点仅验证可见容量。采集 ECC、行重映射和 Fabric 状态，字段不支持时记录未知。发现 PCIe 降速时在负载下复核。
- RDMA 从 `/sys/class/infiniband/*/ports/*` 获取速率、状态、物理状态和链路层。只有交付明确该前缀下的端口都应启用时才使用脚本的 `--rdma-prefix` 与 `--min-link-gbps`。端口 Down 时保留原始状态，按交付接线判断。

## 显存带宽、PCIe、GPU 互联和算力

在空闲的授权 GPU 上执行。容器内使用 CUDA 版 PyTorch 时须能访问目标 GPU，旧环境优先复用镜像而不是升级宿主驱动。

```bash
python3 gpu_acceptance.py --bench --gpus 0,1,2,4 --output cuda.json
nvbandwidth --version
nvbandwidth -l
nvbandwidth -b 512 -i 3 -t host_to_device_memcpy_ce device_to_host_memcpy_ce \
  device_to_device_memcpy_write_ce device_to_device_bidirectional_memcpy_write_ce
```

卡号只是示例。给第三方工具设置 `CUDA_VISIBLE_DEVICES` 为实际空闲卡的 UUID 列表，保留掩码后的 CUDA ordinal 与物理卡号对应关系。至少两张卡才有卡间测试。以已安装版本的 `-l` 为准，明确记录选中的用例。

- 本地显存复制带宽按读写合计。用跨过缓存的大缓冲区测量，确认各卡对比时的缓冲区、计时和负载相同。
- PCIe 分别记录 H2D、D2H。若慢卡集中在某个 NUMA 域，查 `nvidia-smi topo -m` 或 PCI sysfs，按本地 CPU 与内存绑亲和性后复测。例如宿主可用 `numactl --cpunodebind=N --membind=N`，容器可用 `--cpuset-cpus` 与 `--cpuset-mems`。核对 GPU 和上游桥的 `current_link_speed`、`current_link_width`，链路正常协商仍可能有主机侧吞吐异常。
- GPU P2P 保留每个方向及拓扑，分别报告单向与双向合计。双向合计取双向用例的 `Total` 每对结果，工具打印的全矩阵 `SUM` 不能作为一对链路带宽。
- GEMM 记录 FP32（禁用 TF32）、稠密 FP16、稠密 BF16、矩阵尺寸及框架版本。发布的稀疏峰值要按厂商给出的对应稠密口径比较。同型号健康基线应保持相同参数、负载、GPU 选择和 NUMA 环境，可用 `--baseline healthy.json --max-drop 0.15` 比较脚本输出，容差按验收约定确定。

## NCCL 集合通信

优先以业务实际版本和默认 NVLS 配置测单机 AllReduce、AllGather、ReduceScatter。单机可以设置 `NCCL_IB_DISABLE=1` 隔离网卡变量。跨机测试另行配置 MPI/rank、控制网、IB/RoCE HCA 和路由，并从日志确认使用 RDMA 传输。

```bash
# NGPU 在运行前设为 UUID 掩码选中的卡数
for op in all_reduce all_gather reduce_scatter; do
  "build/${op}_perf" -b 8M -e 512M -f 8 -g "$NGPU" -w 3 -n 10 -c 1
done
```

需要测小包延迟时另扫小消息范围，避免长扫描耗尽超时。报告固定消息尺寸的 out-of-place / in-place、`algbw`、`busbw`、`#wrong`、退出码和实际 rank；`busbw` 是集合通信归一化指标，按同集合通信与同卡数的基线比较。

初始化失败时保留默认日志，可用 `NCCL_DEBUG=INFO` 重跑定位阶段，并记录驱动、CUDA 和实际 NCCL 库版本。只有日志指向 NVLS multicast 时才用 `NCCL_NVLS_ENABLE=0` 复测，标记为基础路径绕行。Fabric 显示 Healthy 仍应保留实际 NCCL 错误。对照已有兼容镜像可判断现象是否只出现在某个 NCCL 版本。

## InfiniBand / RoCE

用同一 RDMA 网络上的授权对端。两端选定 HCA、端口和一致的测试参数，RoCE 按两端实际 GID 表分别配置索引。通过对端地址交换连接参数，同时记录数据面实际使用的 HCA。示例为原生 IB。

```bash
# 服务端
ib_write_bw -d mlx5_0 -i 1 -p 18515 -D 10 -s 8388608 -q 4 -F --report_gbits
# 客户端
ib_write_bw -d mlx5_0 -i 1 -p 18515 -D 10 -s 8388608 -q 4 -F --report_gbits "$RDMA_PEER_IP"
```

- 逐端口和方向测量并记录实际完成次数。退出码为 0 但完成次数或吞吐为 0 的运行应标记异常或未完成。结果异常时可用固定迭代数与不同消息尺寸复核，例如同时把两端改为 `-n 4096 -s 1048576 -q 1`。
- 单机可在已接通的不同物理 HCA 间做快速复核，明确标记为同机两网卡结果。跨节点、端口并发和 GPUDirect RDMA 需要各自的实测。

## 工具缺失时

优先找现有二进制和本地 CUDA 开发镜像。在临时目录用已验证的版本构建，记录源码版本或归档哈希、CUDA 和 NCCL 库版本。检查 `nvbandwidth` 的 CUDA toolkit／CMake／编译器要求。构建 `nccl-tests` 时配置 `CUDA_HOME` 与 `NCCL_HOME`，并核对运行时加载的是预期库。无构建条件时保存盘点与已测项，将缺失项列入报告。

- [NVIDIA nvbandwidth](https://github.com/NVIDIA/nvbandwidth)
- [NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests)
- [RDMA perftest](https://github.com/linux-rdma/perftest)

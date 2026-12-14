# R1 before：紧凑专家分组 GEMM 的六形状问题

## 运行与协议

- 项目：`projects/dsh_kimi31pro_glm-5.3-fused-moe`；候选 `r1`。
- 机器：`[private-host]`，仅 GPU 6（UUID 见 task.yaml）；单 GPU，无 NCCL/IB。
- 容器：`nvcr.io/nvidia/pytorch:26.03-py3`，PyTorch 2.11.0a0/CUDA 13.2。
- 计时：原版 `benchmark.py`，每 shape warmup 10 + 15 次 median CUDA event，L2 flush。
- 正确性：完整原版 `check.py` 未执行，不把单个 shape 计时当作通过。
- 时钟：自然状态，记录到的 SM 在 2272–2422 MHz之间，不支持称为锁频样本。

## 五向瓶颈诊断

| 方向 | 证据与观测 | 竞争解释 | 下一步 |
|---|---|---|---|
| 调度 | 每 forward 涉及排序、统计、两次分组 GEMM、多个自定义 kernel 和 shared 的两层 GEMM；尚未拆出 CPU launch 占比 | CPU调用、allocator 和不同 M 的启发式选择竞争 | 对 T=1 与 T=8192 分别记录 CUDA profiler；原 score 保持完全相同计时窗 |
| 计算 | T=4096 首 shape 用 12.118048 ms、153.113 TFLOPS，dense-eq roofline 30.62%；证明总的密集 GEMM 可行，但此时仍有 padding | 大块 GEMM 资源占用、非必要 padding/排序 | 按 active experts 紧缩，T=1 用 lanes=16，而不是全 256 专家 lanes=64 |
| 访存 | 完整 routed weight 表（BF16 W1+W2）在 prepared cache；不支持每次全路由 gather；BMM 只读权重表 | packing/hidden/scatter 增加额外 HBM；未测硬件计数器 | 读取 routing_distribution；比较active mask 及 padding，避免全 TFT 的 N=1 矩阵 |
| 通信 | 单 GPU，没有 rank 通信 | 不适用 | 不计算NCCL/IB |
| 重叠 | 当前全部默认 stream 串行 | shared 与 routed 可并发，但依赖资源争用尚未量化 | 在正确性和stable A/B 后再考虑双流，不能从异步调用宣称重叠 |

## 已知负例

- R0 使用 M=1 routed BMM 以及按每次 routing 展开的完整权重 gather，已淘汰，无确认收益。
- R1 第二形状 T=4127 在首个15次计时期间以 `cublasGemmEx` INTERNAL_ERROR 失败。独立
  `probe_grouped_gemm.py` 在同一张 GPU 上对 M={16,64,128,192,256,384} 的 BF16 BMM 均成功，
  所以不能把错误归咎为简单 M 阈值或 GPU 算力。现在以 R1 phases 同步定位越界/上游异步错误。
- 上述 shape=0 成功但 shape=1 失败，故以首个形状推断全部得分没有合法性，等待修复全矩阵。

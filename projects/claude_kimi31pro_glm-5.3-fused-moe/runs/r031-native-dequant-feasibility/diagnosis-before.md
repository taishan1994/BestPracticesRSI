# R031：packed INT8+INT4 的 native 读取与反量化可行性探针

## 为什么先做探针而不是直接写完整 MoE kernel

R030 只证明 12-bit 级权重编码在 T=17 九 case 数值可行。它同时暴露出一个更硬的问题：仓库内完整官方最佳仍是 C010 的 0.0967，而目标要求六档几何平均严格大于 0.1440、强目标 0.1500。用 1.53125 B/weight 替换 2 B/weight 最多只在内存受限档带来约 1.3 倍；当前 C010 的 T=512/T=1000 分别为 0.0527/0.1014，T=1 为 0.0022，T=8192 虽计算受限也只有 0.5416。若 native 反量化路径的有效读取带宽低于纯流式读取，或反量化 ALU 把内存受限档重新变成计算受限，则整个方向不会接近目标。因此先做一个可独立证伪的 native 探针，而不是在未验证带宽前投入完整 grouped MoE。

本探针只回答两件事：packed 表示能否以接近纯流式读取的带宽被读出并完成反量化；反量化结果是否与 R030 的 FP32/BF16 语义逐位一致。它不回答 GEMM 性能、路由调度、SMEM 往返或官方分数。

## 已测工具上限（不是候选结果）

在同一物理 GPU6（UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`）上，用 PyTorch 做了一次只读/拷贝上限探测，仅用于给本探针定阈值：

- 4 GiB `uint8` 张量 `copy_`：5.8849 ms，读写合计约 1.46 TB/s。
- 4 GiB `uint8` 张量 `max()`：2.9348 ms，只读约 1.46 TB/s。
- 128 MiB `zero_()`：0.0881 ms，写约 1.52 TB/s。

这些数字没有锁频，也没有频率配对，不构成任何 speedup 或官方 peak_fraction 证据；它们只说明该卡在本机工具路径上的可达到流式带宽约 1.4–1.5 TB/s，而不是标称峰值。native 探针必须自己重新测量并结合 SM/memory clock 记录。

## 探针的显式假设

**H1（带宽）**：一个按 `[K,M]` 布局、以 128×128×128 tile 读取 hi INT8、packed INT4 残差和 per-128 FP32 scale 的 CUDA kernel，在整卡权重规模（≥3 GiB packed 数据、超过 L2）上，有效 packed 读取带宽应达到 ≥1.40 TB/s。若低于 1.40 TB/s，则 1.53125 B/weight 的字节收益不足以改变目标可达性，停止 native 路线。

**H2（ALU 重叠）**：同一 tile 结构下，完整反量化（nibble 符号扩展、FP32 `hi*s + lo*(s/14)`、BF16 舍入）相对只读同一批字节的纯流式版本，耗时增加应 ≤1.25 倍。若超过 1.25 倍，说明反量化 ALU 或寄存器/SMEM 路径已经吞掉字节收益；即使数值正确也不进入完整 GEMM 实现，保留失败证据。

**H3（数值逐位一致）**：CUDA 反量化结果必须与 R030 `dequantize_int8_int4_blocks_to_bf16` 的输出逐位相等（`torch.equal`），而不是只在容差内接近。必须显式使用 `__fmul_rn`/`__fadd_rn`/`__fdiv_rn` 或等价手段，禁止编译器把 `hi*s + lo*(s/14)` 收缩成改变舍入顺序的 FMA。必须覆盖负残差 nibble、`-7/7` 边界、零 block、随机 block 和真实 `w1_routed` 权重。

三个假设任一失败即停止该 packed 表示，不启动完整 MoE kernel，不建 C011，不产生官方分数或 trajectory 点。

## packed 布局与门禁

对每个最后 K 维 128 元素 block：

- `scale [K/128, M]`：FP32，`s=amax/127`；零 block 用 `s=1`，与 R030 一致。
- `hi [K, M]`：signed INT8 `q_hi=clamp(round(w/s),-127,127)`，M 连续，便于列合并访问。
- `lo_packed [K/2, M]`：uint8，第 j 字节的低 nibble 存 `k=2j` 的 `q_lo`，高 nibble 存 `k=2j+1` 的 `q_lo`；解码时按有符号 4-bit 做 `v>=8 ? v-16 : v`。
- 反量化：`rs=s/14`（FP32 除法），`w'=hi*s + lo*rs`，再 round 到 BF16。
- 逻辑字节 `1 + 0.5 + 4/128 = 1.53125 B/weight`，与 R030 报告一致。

硬门禁：

- 先通过纯 CPU 测试：pack/unpack 逐位、nibble 符号扩展、scale 布局、错误输入拒绝。GPU 探针的 bit-exact 比较单独执行。
- 只使用物理 GPU6，UUID 必须匹配；只允许一个可见设备。
- 带宽测量使用至少 128 MiB L2 flush、CUDA events、5 warmup + 15 measured、median；纯读与反量化按 AB/BA 交错至少五轮；每轮前后记录 `(SM clock, memory clock)`，不匹配的轮次保留原始数据但不计入比值。
- 不调整 atol/rtol、不删 seed、不筛 case、不修改 R030 脚本或记录。
- 不 native memcheck、不完整 54、不 9 项 audit、不独立构建、不官方六 shape，就不能声称候选或分数；本探针不产生 trajectory 点。

## 通过后的下一步边界

只有 H1 与 H2 同时通过，才进入“单 expert fused dequant + BF16 MMA”原型：prove SMEM 中转、gate/up 交织、per-128 scale、路由计数与 workspace/lifetime；再进入完整 54 correctness、9 项 audit、独立构建、频率匹配诊断和官方六档。若 H1/H2 失败，记录该 packed 布局在本机不可行，不再用理论字节数替代实测带宽。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

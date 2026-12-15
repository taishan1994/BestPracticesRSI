# R031：packed INT8+INT4 native 读取与反量化探针结果

## 最终实际结果

`stream-probe-v5.json` 为 `kind=int8_int4_packed_native_stream_probe`、`status=completed`、`passed=true`、`candidate=false`、`native_status=probe_only`。物理 GPU6 UUID 为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，packed 布局为 hi `[E,K,M]` int8、residual `[E,K/2,M]` uint8（低 nibble k=2j、高 nibble k=2j+1）、scale `[E,K/128,M]` fp32。脚本 SHA `9be059f68acfee5c50fb3507592694fc785e9915ee21d00fe637a3805e9cd469`，CUDA 源 SHA `3e26e899eef4681a54ffde5b590bea20d08ab3707a5da104d5c6efdbc3debd8b`；冻结 R030 脚本 SHA `a20d8950...`，reference SHA `5eb967d...`。

| 项目 | 结果 |
|---|---:|
| packed 只读有效带宽（中位数，5/5 轮） | **1493.61 GB/s** |
| packed 反量化有效带宽 | **1492.92 GB/s** |
| BF16 只读有效带宽 | **1503.87 GB/s** |
| 反量化/只读耗时比 | **1.00047** |
| H1 ≥1400 GB/s | **通过** |
| H2 ≤1.25 倍 | **通过** |
| H3 逐位一致 | **通过** |

五轮全部在 `(SM 2422 MHz, memory 12481 MHz)` 前后完全一致时计入；没有锁频，也没有把不匹配轮次计入。有效字节按 1.53125 B/weight 与 2 B/weight 计算，不是标称峰值。反量化 ALU 没有可测到的额外耗时，说明该 tile 读取路径完全内存受限。

逐位验证：

- 边界用例 `[M=256,K=128]`：覆盖 `-7..7` 全部 nibble、16 个零 block、`scale=1` 零 block 约定，`equal=true`、`mismatches=0`。
- 真实 `w1_routed[0]` `[4096,4096]`：与 R030 `dequantize_int8_int4_blocks_to_bf16` 逐位相等，`mismatches=0`；相对 BF16 权重的最大反量化误差 `6.103515625e-05`，与 R030 的 BF16 反量化误差一致。

## 工具错误的区分

- `stream-probe-v1`：边界比较的形状方向写反（`[K,M]` 对 `[M,K]`），是测试脚本错误；原始记录保留。
- `stream-probe-v2`：真实 expert 比较时把 CUDA 张量与 CPU 张量直接 `equal`，是脚本错误；原始记录保留。
- `stream-probe-v3`：边界用例暴露出 CUDA kernel 的真实 bug——奇数 k 的高位残差 nibble 未取 `>>4`，导致奇数 k 使用偶数 k 的残差；修复后边界逐位通过。
- `stream-probe-v4`：真实 expert 暴露第二个 CUDA bug——`lo` 全 tile 加载没有加 `k0/2` 的 block 偏移，k≥128 的残差行错误地重复第 0 块；修复后真实 expert 逐位通过。
- `stream-probe-v5`：三项假设全部通过。`cpu-tests-v1` 的单条 failure 是测试期望的检查顺序问题，原始日志保留；`cpu-tests-v2` 为 `Ran 4 tests ... OK`。

这些是工具/实现错误，不是数值方案失败。只有 v5 是有效的探针结果。

## 对 roofline 的影响：1.53125 B/weight 仍不足以达标

用实测 1493.61 GB/s 读取 packed 权重、1493.61 GB/s 估算内存受限档、BF16 413.246 TFLOP/s 估算计算受限档，全部 routed+shared 权重共 `6,467,616,768` 个元素：

- packed 全量 `9.9035 GB`，纯读取 `6.631 ms`；
- BF16 全量 `12.9352 GB`，纯读取 `8.601 ms`；
- T=1 仅触达约 9 个 expert（8 routed + shared），packed 约 `0.3468 GB`，约 `0.232 ms`。

按 T=4096/4127/512/1000 全 expert 触达、T=1 约 9 expert、T=8192 取不同 fraction 估算六档几何平均：

| T=8192 fraction | 估算几何平均 |
|---:|---:|
| 0.5416（C010 实测水平） | 0.1362 |
| 0.60 | 0.1385 |
| 0.65 | 0.1404 |
| 0.70 | 0.1421 |
| 0.75 | 0.1438 |
| 0.826（413/500 计算上限） | 0.1461 |

这是估算，不是官方分数，也不包含 grouped GEMM 的路由/tile 效率损失。结论很明确：即使内存受限档达到本次探针的纯流式带宽、反量化零开销，1.53125 B/weight 仍需要 T=8192 达到约 0.77 以上才能严格超过 0.1440，而该值接近 413/500 的理论上限，C010 当前只有 0.5416，因此**仅靠 12-bit 权重编码本身不足以达到目标**。

## 下一步：先找可降字节的精度分配

在投入完整 fused dequant GEMM 前，必须先回答是否所有矩阵都需要 INT4 残差。若 W2 或 gate/up 中至少一个可以只用 INT8 高位，字节可降到约 1.18–1.35 B/weight，按同一实测带宽和 C010 水平的 T=8192 估算，几何平均可到约 0.15–0.17。这个判断比直接写 MMA kernel 更便宜，也更决定性。

因此下一轮先做逐矩阵精度隔离的数值预检：在 R030 的九 case 上分别测试 W1/W2、gate/up 的 INT8-only 与 INT8+INT4 组合。若所有矩阵都需要残差，则记录 1.53125 B/weight 的 native 路线在本机无法达到 0.1440/0.1500，不进入完整 kernel；若存在通过的组合，再按其字节数决定是否进入 fused dequant MMA 原型。

R031 不产生候选、不产生官方分数或 trajectory 点。当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。

# R041 结论：A 侧朝向消除重复解码，但 register 路径仍无法把 decode 藏进权重流

## 摘要

R041a（单 expert、A 侧）H9 逐位通过；H10 失败，token≥512 时 fused/plain 为
3.45×（m=512）与 2.57×（m=4096）。该失败由结构决定：token>128 时有
token/128 个 N-tile，A tile 在每个 N-tile 重解码，token=4096 时重复 32 次。

R041b 用 G=32 个真实 expert 沿 M 堆叠、tokens=128 消除重复：1024 个 CTA、
N-tile=1，每个权重恰好解码一次。H9b 逐位通过（fused 与 plain 逐位相等，
且 fused 与 torch bf16 matmul 也逐位相等）；H10b 失败：fused 1.6108 ms /
plain 0.8100 ms = **1.989×**（门限 ≤0.80×），fused 85.3 TF/s vs plain
169.7 TF/s。packed 字节只有 plain 的 0.703，但读 packed 的有效带宽只有
0.469 TB/s（plain 为 1.326 TB/s），即 decode 没有被内存时间掩盖。

按预登记（H10b ≥1.0 则 A 侧 decode 同样不可隐藏），**永久停止 CUTLASS 2.x
MmaPipelined register 路径的 fused 反量化，两个朝向均停止**。本 run 不产生
候选、不进入 W2/grouped/SiLU、不产生官方分数。

## 方法

- R041a：`int8_rb3_fused_a_gemm_probe.cu/.py`，单 expert W1，A=packed rb3
  权重 `[M=4096,K=4096]` 行主序，B=token 行 `[N=tokens,K]` ColumnMajor(K)，
  C/D `[4096,tokens]` 行主序。token∈{128,256,512,4096}。
- R041b：`int8_rb3_fused_a_stack_probe.py` 把 G=32 个 expert 的 hi 沿维 0、
  残差与 scale 沿维 1 拼接，header.N=G*4096=131072；B 为共享 token block
  `[128,4096]`。单个大 GEMM 同时运行 32 个 expert（1024 CTA），等价于每个
  expert 只解一次权重、route_count≤128 的聚合工作量；不是 grouped 语义。
- 两者 decode 算术、移位寻址、packed 布局与 R039 相同；输入种子、warmup/
  样本、128 MiB L2 flush、AB/BA 五轮、clock 配对协议与 R039/R040 相同。
- 物理 GPU6 单可见设备；不产生候选、官方分数或 trajectory 点。

## 正确性

- R041a：M∈{128,200,256,512,4096} 上 fused 与 plain 逐位相等；
  `packed_reference_equal_r030=True`。
- R041b：`exact_fused_plain=True`；fused vs torch bf16 matmul 的
  max_abs_diff=0.0；fused vs fp32 的 max_diff_over_max_ref=3.13e-3；
  packed 参考与 R030 逐位一致；max_abs_roundtrip_error=7.64e-5。

## 计时：R041a 单 expert（有效轮 3/5）

| tokens | fused ms | plain ms | 比值 | fused TF/s | plain TF/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.4526 | 0.1260 | 3.59 | 9.49 | 34.10 |
| 256 | 0.4352 | 0.1229 | 3.54 | 19.74 | 69.91 |
| 512 | 0.4209 | 0.1219 | 3.45 | 40.82 | 140.99 |
| 4096 | 1.0721 | 0.4168 | 2.57 | 128.19 | 329.77 |

有效轮 3/5；有效轮 SM clock 2392–2415 MHz，memory clock 12481 MHz；
前后不一致的轮次保留原始数据但排除。

token=128 时只有 32 个 CTA（M=4096/128），fused 0.4526 ms 是低并发延迟值，
不能外推；token≥512 的多 N-tile 重复解码与 B 侧探针同一重复因子，也不能回答
“每权重只解一次”的问题。这是 R041b 存在的原因。

## 计时：R041b 堆叠（G=32，tokens=128，有效轮 5/5）

| 量 | fused | plain |
| --- | ---: | ---: |
| 中位时间 ms | 1.6108 | 0.8100 |
| TF/s | 85.33 | 169.68 |
| 操作数字节 | 755.0 MB packed | 1073.7 MB bf16 |
| 有效读取带宽 | 0.469 TB/s | 1.326 TB/s |

- 每轮前后 `(SM clock, memory clock)` 均为 `(2422, 12481)`，5/5 有效。
- plain 达到 1.326 TB/s（拷贝上限约 1.46 TB/s 的 91%），是带宽受限；
  fused 按自身字节只到 0.469 TB/s，说明瓶颈不在内存。
- 若 decode 完全可隐藏，fused 时间应为 0.703×plain ≈ 0.57 ms；实测 1.61 ms。
  纯读取 755.0 MB 在 1.46 TB/s 下约 0.517 ms，decode 额外约 0.801 ms，
  即 decode 时间约为 packed 读取时间的 1.55×（每权重读取约 0.96 ns，
  decode 增量约 1.49 ns）。

## 资源

`cuobjdump -res-usage`（构建产物 `int8_rb3_fused_a_gemm_probe_ext.so`）：

| 内核 | REG | STACK | 动态 smem（启动） |
| --- | ---: | ---: | ---: |
| fused | 246 | 0 | 32768 |
| plain | 252 | 0 | 32768 |

128 线程/CTA；`floor(65536/(246×128))=2` CTA/SM → 8 warps/SM，与 R039/R040
控制相同。提高占用未能改善 R040 中同 decode 次数配置的绝对吞吐，故本 run
不再做 tile/warp 调优。

## 门禁判定

- R041a H9（token∈{128,256,512,4096} 逐位相等）：通过。
- R041a H10（token∈{512,4096} 比值 ≤0.80）：失败（3.45 / 2.57）。
- R041b H9b（堆叠配置逐位相等且 packed 与 R030 一致）：通过。
- R041b H10b（比值 ≤0.80）：失败（1.989×）。

## 解释

- A 侧朝向确实把每 expert 的权重解码次数从 M/128 次降到 1 次，H9/H9b 证明
  实现正确；但在 decode 次数=1、1024 CTA 满 GPU 的条件下，register 路径的
  decode 指令流仍使 fused 比读 BF16 慢 2×。压缩省下的 0.30 字节/权重
  （2.0 → 1.284 B）不足以抵消 decode 指令时间。
- 这与 R040 的结论一致并补上其边界：R040 只能否定 B 侧朝向下的占用率解释；
  R041b 在结构性正确的朝向上确认，限制来自 decode 本身，而不是重复次数或
  tile 参数。
- 因此 register 路径（global→register→smem，MmaPipelined 2-stage）在两个
  朝向下都不可行，按预登记停止。若继续权重压缩，必须换架构：让 decode 与
  权重读取/MMA 真正重叠（producer/consumer 或 warp-specialized），或改用
  无逐元素拼码的格式（例如 FP8 硬件转换 / 带块缩放的 INT8 tensor-core），
  且需重新预登记；本 run 不声称这些路线可行。

## 产物

- R041a：`gemm-probe-v9.json`（driver SHA-256
  `9f4db4787d113b37077cc53b67da8a8e49788b3379b81807934aae9f75228c9d`，
  CUDA 源 SHA-256
  `a262eb912447ee48dabad11254576c903af9d6a7c1f35cf22fd771db21ec2918`）。
- R041b：`gemm-probe-v10.json`（driver SHA-256
  `efb34e1f29bd34359a80ec0180ca6c4cbfe3632b8e84936158aefe03dd33cf3f`，
  CUDA 源 SHA-256
  `771f04f82c532238161d2ba8ce3adceef1927f20fe62891318b0e5a6f56e10b6`）。
- 失败留档：`gemm-probe-v10-prefix-failed.json` 是堆叠包装器只分配 4096 行
  时的错误记录（fused 输出行数与参考不符）；修正为按 header.N 分配后由
  `gemm-probe-v10d.log` 重跑成功。`gemm-probe-v10.log` / `v10b` / `v10c`
  为同一修复过程的原始日志，全部保留。
- 边界：单层 W1 聚合原型；无路由、W2、SiLU、grouped 调度、memcheck、
  完整 54、9 项 audit、独立构建或官方六档。官方最佳仍为 C010 0.0967，
  严格 >0.1440 与 >0.1500 未达到。

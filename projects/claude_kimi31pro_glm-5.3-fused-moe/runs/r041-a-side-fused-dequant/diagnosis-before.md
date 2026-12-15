# R041 预登记：A 侧（权重为 A、token 为 N）fused rb3 decode

## 为什么这是新假设，而不是 R040 禁止的微调

R038–R040 的探针把 packed 权重量放在 **B**（`B[k,n]=W1[n,k]`，M 是 token 行）。
CUTLASS 每个 CTA 负责一个 (M-tile, N-tile)，B tile 在每个 M-tile 上重新装载，
所以权重被逐元素解码 **M/128 次**：M=4096 时重复 32 次。R040 反驳的是“占用率
不足”，并停止了该 B 侧实现与 tile/warp 微调；它没有测试过权重的解码次数本身。

C010 的真实数据流相反：权重是 **A**，`problem(M=4096 输出通道, N=route_count,
K=4096)`，token 是 N。每 expert 的 route_count 在 T=512 时约 16、T≤1000 时
≤128，因此只有 1 个 N-tile，每个权重恰好被解码 **一次**。这两个朝向的 decode
总次数相差最多 32 倍，是结构性差异，不是同一路线的参数微调。

## 已有证据支持该假设

- R037 的流式解码内核在 `[K/128,N,48]` 布局上达到 1.06 T weights/s
  （≈1.36 TB/s，接近 1.462 TB/s 的 VRAM copy 带宽），说明逐元素 decode 在
  足够并发下是带宽受限，而不是 ALU 受限。
- 按指令数估算，全部 6.47G 权重的 decode 约 0.2 ms（188 SM × 4 scheduler ×
  2.4 GHz 的 issue 容量），而 packed 字节在 1.46 TB/s 下约 5.7 ms；decode 有
  条件被内存时间掩盖。
- C010 官方六档时间为 10.335/10.341/0.415/13.702/8.808/8.934 ms；T=512 与
  T=1000 几乎等于 12.94 GB / 1.462 TB/s = 8.85 ms 的权重读取 roofline，
  T=1 为 9 个 expert 约 0.31 ms roofline 的 75%。即当前候选在 BF16 权重下已
  接近带宽上限，压缩是提高 GM 的必要条件，而 decode 次数是压缩能否兑现的关键。

## 本轮变更

新增 `int8_rb3_fused_a_gemm_probe.cu/.py`：单 expert W1，A = packed rb3 权重
（INT8 high + 3-bit bit-plane + per-128 scale，行主序 `[M=4096,K=4096]`），
B = x（`[N=tokens,K]`，ColumnMajor(K)），C/D = `[4096, tokens]` 行主序，即
C010 第一段 GEMM 的朝向。`decode_access` 的算术与 R039 相同（8 字节 high、
3 个 plane 字节、1 个 FP32 scale、`__fdiv_rn`、`--fmad=false`），只是现在它
被 A iterator 调用，每个 (m,k) 只出现一次（N-tile=1 时）。plain 对照为同一
tile/朝向的 BF16 A `PredicatedTileIterator`。tile 固定 128×128×32 /
warp 64×64×32 / 4 warps。

输入、种子、warmup/样本、128 MiB L2 flush、AB/BA 交错、clock 配对协议与
R039/R040 相同。token 数取 {128, 256, 512, 4096}。

## 预登记假设与门禁

- H9：token∈{128,256,512,4096} 上 fused 与 plain 逐位相等；packed 参考与
  R030 逐位一致。失败即停止，保留原始日志。
- H10：在 token∈{512,4096} 上 fused/plain 时间比 ≤ 0.80（预期约 1.284/2 =
  0.64，留出 decode 开销）。≥1.0 则 A 侧假设被反驳。
- 记录 fused 在 token=4096 的绝对 TF/s、以及 fused 相对 plain 的字节比
  （1.284/2）是否兑现；不把单 expert 探针的绝对值当作候选分数。

## 判定与后续

- H9 与 H10 同时通过：确认 R038–R040 的 4× 慢主要来自 B 侧朝向的重复解码，
  而不是 MmaPipelined register 路径本身。允许下一轮设计 grouped A 侧原型
  （256 expert 并发、真实 route_count、C010 的 pair epilogue），仍需重新
  预登记完整门禁；本 run 仍不产生候选。
- H10 失败（比值 ≥1.0）：A 侧 decode 也无法被掩盖，register 路径在两种朝向
  下均不可行，停止该方向并记录。
- 本 run 只覆盖单 expert W1、K=M=4096、单 tile、2-stage MmaPipelined；不含
  路由、W2、SiLU、grouped 调度、memcheck、完整 54、9 项 audit、独立构建或
  官方六档。

## 固定条件

- 物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单可见设备。
- 冻结：R030 `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、
  R037 driver `d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`、
  reference `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。
- 每轮前后 `(SM clock, memory clock)` 完全一致才计入。

## 补充预登记 R041b：G expert 沿 M 堆叠的聚合探针（2026-12-14）

### R041a 单 expert 结果与它的解释边界

`gemm-probe-v9.json`（token∈{128,256,512,4096}）H9 逐位通过。H10 失败：
token=512 比值 3.454、token=4096 比值 2.572。该失败在预期内：token>128 时
N-tile 数 = token/128，A tile 在每个 N-tile 重解码，token=4096 时重复 32 次，
与 B 侧探针的重复因子相同。因此 R041a 只证明 A 侧朝向本身正确，不能回答
“N-tile=1 时 decode 能否隐藏”。token=128 时只有 32 个 CTA（M=4096/128），
fused 0.4526 ms 是 32 CTA 的延迟受限值（21.5 MB packed 仅 48 GB/s），也不能
外推。

### R041b 设置

把 G 个真实 expert 的 packed/A 布局沿 M 堆叠成一个大 operand：A 数据分别是
`hi` 沿维 0 拼接（`[G*4096, K]`）、残差沿维 1 拼接（`[K/128, G*4096, 48]`）、
scale 沿维 1 拼接（`[K/128, G*4096]`），header.N 设为 `G*4096`，decode 代码
不变。B 为 token block `[tokens≤128, K]`，所以 N-tile=1，每个 expert 的
权重恰好解码一次。单个大 GEMM 同时运行 G 个 expert，CTAs = 32G，等价于
G 个 expert 并发、每个 route_count≤128 的 C010 第一段 GEMM 的聚合工作量
（相同的 A 字节、相同的 decode 次数、相同的 MMA）。这不是 grouped 语义
（token 不按 expert 路由），只用于测 decode 能否被权重流掩盖。

- G=32、tokens=128：1024 个 CTA，覆盖 188 SM；A packed 约 755 MB，
  plain 约 1.07 GB。
- H9b：该配置 fused 与 plain 逐位相等，packed 参考与 R030 逐位一致。
- H10b：fused/plain 时间比 ≤ 0.80（若 decode 可隐藏，字节比约 0.70）。
- 记录 fused/plain 的 TF/s；单点绝对值不作为候选分数。
- 判定：H10b 通过则确认朝向修正可兑现压缩收益，允许设计 grouped A 侧原型；
  ≥1.0 则 A 侧 decode 同样不可隐藏，停止 register 路径。


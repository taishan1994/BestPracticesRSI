# R051 / H23 预登记：compact partial 的 launch-bound 单变量消融

## 父证据与假设

R050 的等价 `partial[blockIdx.y*9*4096 + global_m + 2*lane]` 消除了 R049 W1 的 8B stack，unit 通过、18 条 T=1 数值通过；但四个有效轮的 C010 median `0.4136959910392761 ms`、R050 `0.38092800974845886 ms`，时间比 `0.920792122716736`，相对 `<=0.90` 和绝对 `<=0.350 ms` 均失败。其有效轮混有 `2272/2280/2287 MHz`，不能用 R048 与 R050 的跨进程 median 单独归因于 `minBlocksPerSM`。

H23 可反驳假设：固定 R050 的 compact partial、half-K、MMA 和完整数据映射，只撤销 W1 的 `minBlocksPerSM=6` 编译目标，检验 no-cap 与 cap6 的差异。若 no-cap 满足正确性及联合速度门限，同时同窗口 cap6 较慢，才支持该编译变量归因；实测若不成立则拒绝，不用资源 API 或跨时钟样本补造结论。

## 实现边界

- 新主候选是独立 CUDA/driver/unit/canonical build。CUDA 只把 R050 的 `__launch_bounds__(THREADS, First ? 6 : 1)` 改为 `__launch_bounds__(THREADS)`；其余正文完整保持。
- 独立加载已经冻结且验证的 R050 cap6 `.so`。两个实现共享同一组 pack 后 weights，但各自独立 output/workspace，实际运行真实八条 routed expert 和 shared expert、W1/finish/W2/combine、FP32 accumulation 及 BF16 round-trip。
- 不减少 K/top-k/shared expert，不缓存答案，不改 fragment pack、reference、numeric stress、tolerance、官方 shape 或官方 trajectory。

## 静态准入

编译前后均比较 parent hash 和 canonical/frozen hash。要求真实 SM120 `.o/.so`，W1 no-cap `<=44 registers`、CUDA API theoretical blocks `<=5`，全 kernel `stack/local=0`，W1/W2 无非零 compiler local；W2 指令文本与 R050 不变，W1 保留四个展开 HMMA 和一条真实 loop-carried FP32 accumulator 链，finish 保留 store 且无 HMMA。`__launch_bounds__` 必须已从两分支均移除，而不只是 metadata 改名。

若编译、指令、地址语义或零 spill 不满足，不运行正式 forward。resource API 只是理论上限，不能当实测 occupancy/stall/MFU。

## 数值与 unit admit

- 新 unit 检查所有 fragment 坐标及边界 tile、low/high half-K partial、shared/dynamic route、重复 expert、输入重算、独立 output、pack 不改原权重、真实 resource query；并在同一输入上比较 no-cap 与 cap6 的 output/workspace。
- 正式数值沿用 seed `42,123,456` 与 `nominal/small_hidden/large_hidden`，上游 source/reference/tolerance 不变。C010 和 no-cap 共 18 条准入记录；cap6 额外保留 9 条消融记录。任一失败即不进入 timing。

## 同窗口性能协议与拒绝条件

保留原 R050 主 pair 的五轮 AB/BA：每轮 C010/no-cap 顺序反转，每实现每轮 10 warmup+15 samples，每 sample 前 flush 128MiB L2，CUDA event median，保存主 pair 的 150 samples。随后每轮执行另外一对顺序反转的 C010/cap6 pair，同样 10+15+flush，额外保留 150 samples；总计 **300 samples**。

主 pair 和 cap pair 分别记录 clock boundaries，另保存共同 outer before/after；主 pair 两端时钟不同则该轮主速度无效，cap pair 同理。五轮都保留，至少三轮主 pair 时钟匹配。对于 no-cap/cap6 的因果描述，只使用两个 pair 及 outer boundary 全部匹配的 joint-valid 轮；至少三轮 fulfilled 才可做综合同窗口归因。不同频率窗之间不拼接为硬件收益。

主 no-cap 的晋级同时要求：18 条主正确性记录通过、>=3 个 main-valid 轮、联合 median `no-cap/C010 <=0.90`、no-cap median `<=0.350ms`。C010 与 R050 cap6 本体边缘曲线均不得拿来选择最佳样本；secondary pair 的结果不代替主 pair。

没有通过则不创建 C011，不调用生产/native54/memcheck/9 audit/官方六shape，也不登记官方分数。即使通过 T=1 probe，也只是继续生产验收的必要条件，不是 `>0.1440/0.1500` 的官方结果。

固定 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`；launcher 在 CUDA import 前绑定 UUID/`TORCH_CUDA_ARCH_LIST=12.0`。不使用网站或其他模型优化 trace，`knowledge_uses=[]`。不 commit/push。

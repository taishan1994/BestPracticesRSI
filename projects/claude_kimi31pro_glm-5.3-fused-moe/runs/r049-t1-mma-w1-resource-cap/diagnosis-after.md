# R049 / H21 结论：理论 6 CTA/SM 达到，但 W1 出现 stack，静态准入拒绝

## 调度与计算

- R048 真实父源保持：W1 grid `[576,2,1]`、两个互不重叠 K half、每 CTA 256 threads / 8 warps，真实 m16n8k16 BF16 MMA，九个 routed/shared route、W2、down 和 combine 不变。
- R049 候选唯一计算编译目标为 `__launch_bounds__(THREADS, First ? 6 : 1)`。源码审计去除此属性和新增 host 查询后，与 R048 冻结计算源一致。没有减少 K、top-k、真实权重读取或 shared expert。
- H21a host-only 对象：W1 44 regs / 理论 5 CTA/SM，W2 40 regs / 理论 6 CTA/SM；两者指令文本各 104 条，与 R048 父对象分别一致。
- H21b 真实 SM120 对象：W1 40 regs / 理论 6 CTA/SM，W2 40 regs / 理论 6 CTA/SM。W2 的完整 104 条指令文本仍与父对象一致。W1 为 112 条，四个展开 HMMA 与真实回边仍仅构成一条完整 FP32 accumulator 链。
- 以上是编译资源与静态指令事实，不是 active occupancy utilization、stall 或延迟测量。

## 访存与失败边界

- 候选 `cuobjdump --dump-resource-usage`：W1 `REG:40 STACK:8 SHARED:0 LOCAL:0`；其他 finish/combine/W2 stack/local 为 0。真实 CUDA API 对 W1 返回 `localSizeBytes=8`。
- SASS 确认 `STL [R1], R6`、`LDL.64 R20,[R1]`、`LDL.LU.64 R22,[R1]` 和 `STL [R1+0x4],R23`；父 W1 没有这些 stack/local 指令。四条都在展开 K loop 外，但没有据此放行。
- 预登记的零 stack/local 条件失败，因此 H21b 被停止。没有运行工程 unit、正式 forward、18 条数值或正式计时；不能把静态资源变化、单次 host query 或编译成功当作性能收益。
- 不推导 stack 指令的延迟、DRAM 流量、cache hit 或影响量；本轮无 hardware counter。

## Host、通信与依赖

- 第一次编译使用 host ambient 多架构配置，`sm_75` 因 BF16 MMA 需要 SM80+ 而失败。没有完整候选对象、unit 或 forward。保留 raw log/launcher，后用 `run_logged.py --env TORCH_CUDA_ARCH_LIST=12.0` 在同一 UUID-masked Python 进程中只编译 SM120，候选 CUDA 源未变。
- 新增 `resource_probe` 仅是 host CUDA metadata query，不属于 GEMM 计算，也不修改 workspace、stream、输入/路由或 pack。
- 原 host-only diagnostic 与正式失败候选是两个独立对象；后者尚未经过 unit 或正确性验证。两者均不创建 C011。
- 真实 W1 loop SASS 包含最终 HMMA 到下一次首个 C operand 的 loop-carried 依赖；没有把 BF16 Tensor Core 误称为 FP32 Tensor Core。

## 结果与后续

- 正式 correctness records = **0**，正式 timing samples = **0**，unit runs = **0**。H20a/H20b 均为 not evaluated，不是 passed。
- 选择：保留所有失败日志、源、真实 `.o/.so`、SASS/resource、诊断、manifest 和 failed Dashboard；不进入 native54、memcheck、9 audit、官方六-shape，不产生 peak fraction。
- 后续若改变代码数据流/liveness 来消除 stack，或沿更清楚的调度瓶颈建立新候选，必须独立预登记并重新 unit/18 条/同频 ABBA；不得通过降低本轮零 spill 门槛重测同一对象。
- 官方轨迹仍仅 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`。没有 C011、没有新增官方点、没有严格超过 `0.1440` 或 `0.1500` 的结果。

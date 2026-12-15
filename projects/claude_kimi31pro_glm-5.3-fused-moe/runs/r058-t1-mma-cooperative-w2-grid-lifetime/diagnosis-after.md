# R058 / H30 实测后诊断

## 已确定结果

- 临时 grid handle 的真实 SM120 对象为 40 registers、理论 6 CTA/SM、stack/local=0；这些是静态/API 资源，不是实测 active occupancy utilization。
- 独立 host 审计核验了 5 条 compiler divergence slow path 的精确 opcode/operand。`CS2R R2, SRZ` 同时清零 R2/R3，配合全 1 mask 的 `MOV R0, 0xffffffff`，旧三条 `MOV` 的预期被窄化为这一确定等价形态；未作无约束规则放宽。
- 三条真实 grid membar/arrival/strong-wait/cache-invalidate/yield 协议完整，所有 DIV 返回支持的下一指令，两个 EXIT 均在第三条 grid dependency 后。
- v1 driver 在 import 时因 future 前残留额外 docstring 而失败，0 tests/0 forward；v2 unit 的独立 W2 half-reference 漏切 hidden K half，1 test error/1 forward。两次原始日志及 frozen v1 source 均保留。修复后的 unit 无 skip 通过 1 test/1.355 s。
- 完整 H20 后，C010 与候选各 9 条，共 18/18 数值通过；全部 finite、bad_elements=0。
- 五轮 AB/BA、每实现每轮 10 warmup+15 CUDA-event samples、128 MiB flush 已完整执行；150 samples 全保留，4/5 同频轮有效。
- 在这一个 timing 窗口中，C010 median=0.4193280041217804 ms，R058 median=0.3962880074977875 ms，时间比=0.9450549536460205。原始 driver's H16_* JSON key 按预登记代表 H20，不能与旧轮次混称。
- 两项速度门限均失败：0.9450549536460205 > 0.90，0.3962880074977875 > 0.350 ms。没有生产 candidate、native54、memcheck、9 audits、官方六 shape 或新 official peak fraction。
- 实际计时对象再次 dump，与 unit/静态同步审计对象完整 SASS 相等，40 registers/stack0/local0/shared1056，八条 BF16 HMMA 及两条 W1 128-bit loads 保留。

## 边界与不能推断的内容

未采硬件 counter、phase-local 事件、stall、DRAM、L2 hit、MFU 或 active occupancy utilization；不得由总时间反推 phase 占用。R058 与 R056/R055 的其他 timing 窗口不能拼成严格收益。逻辑权重 bytes/time 不是 DRAM 带宽。静态固定映射只说明哪些 CTA 被源代码选中做某段工作，不等于 phase 时间分解。

源码可独立确定：W1/W2 balanced virtual grids 虽已覆盖 1128 resident CTAs，但 W1 finish 仍仅 `blockIdx.x<9`，每线程循环 8 次；最终 combine 仅 `blockIdx.x==0`，每线程循环 16 次。每个 hidden/output 元素的 finish/combine 运算相互独立，固定 rounding 和 route 加法顺序可以逐元素保持。

## 下一轮 H31

保持 R058 两套 GEMM、W1/W2 partial、动态 routing、三条真实 grid.sync、workspace 和官方协议不变。仅把 finish 的 9×2048 个元素映射为 72 CTA×256 threads，每线程恰好一个元素；把 combine 的 4096 个元素映射为 16 CTA×256 threads，每线程恰好一个元素。无减少真实计算、无 cache answers、无改变 BF16 rounding 或 shared-first/routed 0..7 order。先冻结源、映射/refs unit 和资源/同步审计，后再进行一次完整 H20，晋级门限继续保持 median(candidate/C010)<=0.90 且 median(candidate)<=0.350 ms。

`knowledge_uses=[]`；未使用其他模型或网站的优化 trace，不 commit/push。

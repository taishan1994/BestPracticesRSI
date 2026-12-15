# R051 / H23 结论：取消 launch-bound 没有产生新指令，预登记静态门限失败

## 数据流、调度与指令

- 新源只把 R050 `__launch_bounds__(THREADS, First ? 6 : 1)` 改成 `__launch_bounds__(THREADS)`；compact partial 地址等价关系、grid `[576,2,1]`、half-K、真实 `m16n8k16` BF16 MMA、每 CTA 一条 loop-carried FP32 chain、ordered low+high finish、W2/combine 全部保持。
- 真实 SM120 编译对象：W1 **40 registers、CUDA API 理论 6 CTA/SM**、stack/local=0。预登记要求“不保留 cap6 register pressure”的 API `<=5`，因此 `w1_theoretical_at_most_five_without_six_cta_target=false`，没有放行。
- 与冻结 R050 cap6 对比，W1 **104条指令逐条完全相同**，W2 104条、finish 和 combine 的指令文本也全部一致，且四个 kernel 资源相同。整份 `.o/.so/SASS` 不相同，因为文件名、mangled symbol 等元数据不同；结论严格限于逐条指令文本与资源，不宣称整个二进制相同。
- 这个结果反驳了“移除该 launch-bound 就能得到另一种 W1 指令/资源状态”的预期；不能再用这个开关解释 R048/R050 的跨进程表现差异。它既不是加速证据，也不需要为了证明失败而放行一个已确定静态失败的对象。

## 准入与实际执行边界

- 首轮到第四轮分析器都在编译前因 unit path、语法和 path assertion 停止；第五轮真实编译成功，但 `cuobjdump` 仍使用旧 `.so` 名字，未执行 forward。
- 第六轮 Ninja 显示无编译工作，读取正确的 `.so`，完成 SASS/resource/依赖链转储；仅在写 report 时遇到 analyzer namespace `NameError`。
- 第七轮复用完全相同的对象，先验证所有已写静态转储 hash，再运行同一分析，确认一个 gate 失败；报告 `forward_calls=0`、unit=0、正式数值=0、正式 timing samples=0。
- 后续 host-only verifier 第一次误用 `run.parents[2]` 为 ROOT、第二次引用 manifest 中未存的 shared-object 路径键，均在执行前停止且未生成 result；修正为真实项目层级以及显式 frozen `.so` 路径后，四 kernel 指令、对象、源 hash 和所有失败日志均验证通过。输出脚本经三次修订，不能把它的流程失误写成 kernel 或数值失败。
- 没有 unit launcher、没有 `probe-v1.json`、没有 build-probe、没有 C010 rebuild。原来规划的 **300个计时样本没有执行**，不是为零样本选择或删除，而是因为静态拒绝后根本没有进入性能 protocol。

## 结论与后续

- H20a/H20b 是 **not evaluated**，不是 numeric fail 或 speed fail；没有新官方六shape结果，`peak_fraction=null`，不创建 C011。
- 官方轨迹仍仅 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`，没有严格超过 `0.1440/0.1500` 的结果。
- resource API 仍只是理论上限，不能声称 occupancy utilization、stall、cache hit、DRAM 或 MFU。本轮无 NCU/NSYS，也不能用 R048 phase breakdown 代替此对象阶段时间。
- 若继续，必须改变真实计算/独立 accumulator 调度或别处工作方式，并以真实对象证实指令差异；不能重复一个已经证明指令相同的 launch-bound 开关。仍须预登记后独立通过数值、联合同频计时及后续生产/native54/memcheck/audit/官方六shape。
- 本轮未使用知识卡、网站或其他模型优化 trace；不 commit/push。失败实验与 helper 错误源、原始日志、实际对象及 SHA256 均保留。

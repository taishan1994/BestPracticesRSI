# R050 / H22 结论：compact partial 静态与数值通过，联合速度门限失败

## 调度与计算

- 实际候选保留 R049 的 W1 编译目标 `First ? 6 : 1`，只把 W1 partial 地址由 `((int64)blockIdx.y*9+route)*4096+local_m+2*lane` 改为等价 `blockIdx.y*9*4096+global_m+2*lane`。
- `global_m=route*4096+local_m`；grid `[576,2,1]`、每 CTA 两个 K half、每 warp m16n8k16 和四个展开 HMMA 的一条完整 FP32 loop-carried chain 均未改变。partial 仍为 `[2,9,4096]`，finish 仍固定 low+high 后 BF16 gate/up、SiLU*up；W2/combine 与真实路由、shared expert 完整保留。
- W1 从 R049 的 40 regs + 8B stack 变为 **40 regs + 0 stack/local**。API 理论上限 W1/W2 为 6 CTA/SM；W2 的 104 条指令文本与 R048 完全相同。W1 源改动可验证只涉及 partial 地址与注释；这证明达到资源准入，不证明性能改善。
- unit 与正式 probe 的完整 SASS 一致，真实 `.o/.so`、resource 和 hash 均冻结。

## 数值与工程测试

- 第一次 unit launcher 的 mask 错写为 `GPU-d1c81c9d-...`，尽管 raw unittest 显示 OK，该启动记录没有用于放行。正确 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36` 下重新复用同一对象执行，1 test，1.143s，exit 0，无 skip，记录为 `unit-v2.log`。
- 正确 UUID 的 unit 覆盖 fragment 坐标、tile 边界、low/high half-K partial、shared/dynamic route、重复 expert、输入重算、输出 storage 独立和 pack 原权重不变。resource probe 检查 <=42 regs、6 CTA API 与 0 local。
- T=1 probe 产生 **18 条** C010/R050 对 Torch reference 数值记录，全部 passed/finite、`bad_elements=0`。三个 seed 和 nominal/small_hidden/large_hidden 的 tolerance 未修改，工程 unit `<0.002` 未用作正式 tolerance。
- 18 条通过不是 native54，也不是生产候选或官方六-shape。

## 访存、host、通信与重叠

- 本轮无 NCU counter；没有实测 stall、DRAM、cache hit、active CTA utilization 或 MFU。理论 occupancy 上限增加不能替代这些测量。逻辑权重字节/时间也不是实测 DRAM 带宽。
- BF16 fragment pack 在 formal correctness/timed calls 前完成且不改原权重。正常工作仍含 W1、finish、W2、combine 以及 output allocation；未新增 host 同步或异步计时的排除项。
- 未单独重跑 NSYS，故不能从本轮总 event time 推断哪个 kernel 获益或退化，也不能把 R048 的独立 kernel duration 当作 R050 阶段数据。
- source 预检第一次把 W2 分支后的 forward 注释也纳入比较而停止，未编译/forward；保留 attempt 与最终预检 helper。预检和证据辅助不改变 kernel 或协议。

## 性能事实与选择

- seed 2026，五轮 AB/BA，每实现每轮 10 warmup+15 samples、每 sample 前 128MiB L2 flush；共 **150 个 timing samples**，全部保留。第 3 轮 `[2287,12481] -> [2272,12481]`，保留但不计为有效，其他四轮起止相同。
- runner 报告四组有效轮的 C010 median `0.4136959910392761 ms`、R050 `0.38092800974845886 ms`、时间比 `0.920792122716736`。**相对门限与绝对门限均失败**：分别高于 `0.90` 与 `0.350ms`。
- 有效轮混合 `2272/2280/2287MHz`；不把 report 中的综合 median 或与父轮差异包装成同频收益。仅观察的第 4 轮 `[2272,12481]` 中，R050 C010=0.428032ms、R050=0.380928ms；R048 所有轮也是 2272MHz、C010=0.406528ms、R048=0.370688ms。C010 自身变化表明不能据一次窗口断言 resource-cap 的因果退化。
- 结论：不创建 C011、生产候选或官方分数。后续若继续同一技术线，必须独立测试 compact/no-cap、compact/6-CTA 和 C010 的同频配对，隔离 launch-bound 单一变量；不能用跨轮 median 补造收益。
- 官方轨迹仍为 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`。没有严格超过 `0.1440/0.1500` 的结果，没有新增官方轨迹点。失败 round 需 manifest 和 Dashboard 同步登记，无 commit/push。

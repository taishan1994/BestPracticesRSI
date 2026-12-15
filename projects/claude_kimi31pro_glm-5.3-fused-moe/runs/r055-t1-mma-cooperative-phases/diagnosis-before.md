# R055 / H27 预登记：单 cooperative kernel 的四阶段真实依赖边界

## 可反驳假设与父实现区别

直接父实现是已完成全部 H20 并因速度失败的 R054，而不是静态拒绝的 R053。R054 filtered NSYS 证实 W1→finish→W2→combine 的真实顺序，W1 阶段占比最高；当前没有将不同 profile/timing 窗口差值认定为 launch 收益的依据。

H27：保留 R054 W1 pair128、unroll 2、单 FP32 链、两个 half-K partial、W2 unroll 4 和原 epilogue，把原来四次 stream launch 改为一个 grid.x=576、256-thread 的 cooperative kernel。每个 CTA 顺序执行 `blockIdx.y=0,1` 对应的两块 W1 virtual tile，然后 `this_grid().sync()`；block 0..8 执行原 route-wise finish；第二个 grid sync 后各 CTA 执行一个原 W2 tile；第三个 grid sync 后仅 block 0 执行原 shared-first、八路 routed 的 combine。全局 grid sync 负责真实生产者/消费者边界，不是跳过 partial、hidden 或任何专家。

目标是减少 kernel 间 gap 和三处 launch 路径，同时保持每 tile 的原 B fragment 地址和 K 循环。通过与否完全由相同 H20 判断，不以理论少三个 launch 推出多少微秒收益。项目中既有 C009 device descriptors 和 R044–R054 T=1 kernel 系列均不是该 cooperative 四阶段执行结构。

## 源、对象与同步不变量

- 新 canonical/frozen 文件，不改 R054 canonical、构建对象、reference、C010、unit 或 probe。W1 `[E,K/32,N/8,32,2,4]` 的 aligned 16 B lane pack 与 W2 `[E,N/8,K/16,32,4]` 不变，打包前做，无输出/输入/expert-id 缓存。
- W1 virtual grid 仍等价于 `[576,2,1]`，每 CTA 执行两个 half；W2 virtual grid `[576,1,1]`；finish 9 个 route；combine 1 个。每个 half 的 c0/c1 初始化、K32 pair128 body、先 b.xy 再 b.zw、单 loop-carried FP32 accumulator、low+high finish、BF16 gate/up round-trip、SiLU×up、BF16 hidden/down、固定 combine 顺序均保留。
- 仅一个 fused kernel，三条真实 grid-wide memory/execution 边界。必须用 `cudaLaunchCooperativeKernel` 和当前 stream；不能以普通 launch 代替 grid.sync，也不能为避开 launch error 改回旧四 kernel 并记为 H27。
- 576 CTA 必须满足实测 CUDA API occupancy 容量 `multiProcessorCount*theoreticalBlocksPerSM >= 576` 且 device `cudaDevAttrCooperativeLaunch=1`。资源预登记 fused `<=56 registers`、理论 `>=4 CTA/SM`，所有对象 stack/local=0；这是 cooperative residency 静态必要条件，不是 active occupancy 或性能证明。
- 工作区仍 405504 B，无新增 state/counter。每次 freshly execute 全部 partial、hidden/down 和输出，未初始化 workspace 不预清零，三处 grid sync 后才读对应 phase。允许 host 在 launch 前创建新的独立 output，不覆盖上一轮返回 tensor。
- fused SASS 必须实际含 W1 两条 128-bit loads、四条原序单链 HMMA，W2 四条原序 HMMA；预计总计八条 HMMA（若编译器复制 phase body，则未达该对象结构，停止而不是挑选阶段）。partial/hidden/down/output store 与编译后的 grid barrier 指令/符号均须存在；finish 不得偷换 BF16 rounding 或把 W2 K 重新排序。
- 独立 unit 包括原全部 lane、非原点、K2032/2048、动态及重复 expert、partial/hidden/down/output、fresh input、独立输出、16-byte misalignment 拒绝；先 poison workspace，再 forward，重复同输入调用必须完整重算且 deterministic equal，随后改变 input/route 必须和独立 reference 一致。一个 test，无 skip。

## 正式 protocol 与晋级

静态资源和 cooperative 能力不通过则 0 unit、0 正式数值、0 timing samples。通过后才独立跑 unit，再冻结 unit/构建结果并重编译 timed object。

H20：seed 42/123/456，nominal/small_hidden/large_hidden，两实现共 18 条，原 tolerance、全 finite、bad_elements=0。seed 2026，五轮 AB/BA，每实现每轮 10 warmup+15 samples，每 sample 前 128 MiB L2 flush，CUDA event median，原样保存所有 150 samples 和每轮起止 clocks，至少三有效同频配对。晋级同时要求 `median(R055/C010)<=0.90` 且 `median(R055)<=0.350 ms`。失败保留原始对象和失败样本，不重跑挑选窗口。

即使 probe 同数和速度都过，也仍只是 diagnostic；必须再完成生产 `_get_packed_weights` identity/version/`_apply`/`load_state_dict`/workspace/stream、native54、memcheck、9 audits 和独立官方六 shape，才能增加官方轨迹点。目标严格 `>0.1440`，强目标严格 `>0.1500`。

`knowledge_uses=[]`；不使用其他模型或网站上的优化 trace；没有硬件 counter 时不写 DRAM/stall/cache/MFU/active occupancy utilization；不 commit、不 push。

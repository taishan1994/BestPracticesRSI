# R054 / H26 诊断闭环：pair128/unroll-2 数值通过，联合速度失败

## 本轮真实改变与结果

以 R053 为直接父实现，只把 W1 主循环 `#pragma unroll 4` 改为 2；W1 `[E,K/32,N/8,32,2,4]`、每 lane 对齐 16 B 读取两个原序 K16 fragment、单 FP32 accumulator 链、W2、fixed-order finish 和九路 combine 不变。真实 SM120 timed object 的 W1/W2 为 40 registers，CUDA API 理论 6 CTA/SM，四 kernel 零 stack/local spill；W1 两个展开 body 各含两条 `LDG.128.CONSTANT` 和四条 BF16 HMMA。理论 occupancy 不是实测 active occupancy utilization。

独立 unit 为 1 test、1.104 s、无 skip。正式 seed 42/123/456 × 三 stress × 两实现共 18 条数值全部通过，全 finite、bad_elements=0。五轮 AB/BA 的 150 个 CUDA event samples 全保留；4/5 轮起止时钟相同，第 2 轮 SM 2272→2280 的整轮保留但不纳入汇总，未替换或挑选样本。

- C010 median-of-valid-round-medians：0.4055039882659912 ms。
- R054 同口径：0.38092800974845886 ms。
- R054/C010 时间比：0.9393939906173951；baseline/candidate：1.0645160709861183。
- 联合要求为 `ratio <= 0.90 && candidate <= 0.350 ms`，两项均失败。
- 失败阶段为 timing，不是 correctness 或 CUDA exception；process exit 1 来自完整测量后的联合门限。

没有 production candidate、native54、memcheck、9 audits、官方六 shape、C011 或 `peak_fraction`。官方真实轨迹仍仅 C001 0.0908、C004 0.0939、C008 0.0953、C010 0.0967。不得将本轮与 R052/R050 不同窗口拼接收益。

## Nsight Systems 独立诊断

实际 Nsight Systems 为 2026.1.2.63-261237296639v0。使用已验证 timed shared object 和真实输入，每实现 10 warmups、15 个完整 NVTX-labelled 调用，产生原始 `.nsys-rep`/`.sqlite`。profile clocks 从 `[2295,12481]` 变为 `[2272,12481]`，没有锁频；profile 不做正式每-sample L2 flush，并且 NVTX range 包含真实输出 finite 检查。因此这里没有任何正式 timing sample、同频比较或官方分数。

只读解析以同一 globalTid 且 API 完整落在 NVTX range 内为 runtime 前提，再以 correlationId 关联 GPU kernel。v1 AST 通过但数据验收停止，因为 `CUPTI_ACTIVITY_KIND_KERNEL` 的名称列是 StringIds 整数。原始 `timeline-names-v1.log` 联表后确认首个候选标签恰好有 W1→finish→W2→combine，随后五个 PyTorch finite-check kernels。v2 保留原始 StringIds，解码三个名称字段后复用 v1 全部关联、顺序、对象 hash 与数量检查：30 ranges、330 条 label-associated GPU kernel rows、60 个候选 custom kernels，全部通过。旧源码、旧日志和两个未生成的 v1 output 状态均未被伪造成通过。

15 个候选标签内的每阶段 GPU durations：

| phase | 样本数 | min (ns) | median (ns) | mean (ns) | max (ns) |
|---|---:|---:|---:|---:|---:|
| W1 | 15 | 207076 | 207812 | 207833.2667 | 208356 |
| finish | 15 | 2976 | 3008 | 3008.0667 | 3104 |
| W2 | 15 | 99682 | 100034 | 100136.2667 | 100898 |
| combine | 15 | 4576 | 4672 | 4672.0667 | 4832 |

这些是 filter 后的 CUDA timeline 观察，不是 H20 timings。不能由 per-phase medians 之和或它们与正式 event median 的差推出 host/launch 开销，也不能推断 cache hit 或 DRAM 流量。

## 五方向瓶颈闭合

- **调度/launch：** 真实四个 custom kernel 的启动顺序、grid 和完整 correlation 已核验；三处串行依赖是 W1→finish→W2→combine。采样窗口不同，尚无依据把某一微秒差值归因于 launch/allocator。
- **计算：** W1/W2 保留 8 routed + shared、真实动态 expert id、每个 selected weight、单 FP32 partial halftime、SiLU×up 和九路输出；padding MMA fragment 不代表删除真实计算。单链 HMMA 与真实对象存在，不等于 MFU 已测。
- **访存：** 静态对象证明 W1 使用两条 128-bit B loads 的展开 body。452984832 B 是逻辑 selected BF16 权重字节，除以时间是 logical rate，不是实测 DRAM 带宽；cache hit、实际 bytes moved 均未测。
- **通信：** 单卡算子，无跨设备通信；route-to-expert gather 与普通权重读取不得称作拓扑通信或 misrouting。
- **重叠：** 当前为同一 stream 顺序执行，没有独立通信或 prefill 重叠。profile 没有作可归属的并发收益验证，不声称 overlap。

下一轮必须从主时间 W1 及四阶段依赖中选择实际新结构，同时把 L2 flush、clocks 和 paired AB/BA 保留在正式端到端比较里。不得再次仅微调旧 unroll 取得结论，不重复 R053 44-register 静态拒绝、R049 spill、R051 单纯 launch-bound ablation 或 R047 双 accumulators。

## 数据、主机与晋级边界

原始 verifier v1 因 launcher 预置 `KERNELBENCH_BUILD_DIR` 的一致性断言遗漏而停止；v2 只补齐对真实 launcher 的严格检查并重新 dump/比对 timed object，没有重新计时或修改 protocol。辅助路径写错、目录目标 Write、外部辅助文件 EACCES，以及一次把无效 parser 内容误写至项目 `AGENTS.md` 都是 host-side 失败，未被当成 CUDA/performance failure。项目说明已从误写前完整 Read 逐字节恢复：14 行、559 B、SHA256 `d152e5a4b3bb2c8e1cc332f7d54a2685d95a53ebf03056bc94e04443d7feb912`；无无效内容被执行，无原始实验记录删除。

Profile timestamp 只合法性检查，不重跑 profiler 追求更好数字。NCU 仅确认可执行路径，未执行 counter profiling，故 active occupancy、DRAM、stall、cache、MFU 均不写实测值。只读/离线 Dashboard 验证也不等于浏览器或 live-service 图形验收。

`knowledge_uses=[]`；没有使用其他模型或网站的优化 trace；不 commit、不 push。

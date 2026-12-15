# R049 / H21 预登记：先核实 W1 资源容量，再隔离编译调度变量

## 范围与父证据

- R048 已完成、登记失败并导出 Dashboard。18/18 T=1 probe 数值通过，五组配对全有效，正式 median `0.37068799138069153 ms`、时间比 `0.911838778559875`，两个速度门限都失败。不使用网站或其他模型优化 trace，没有使用新知识卡。
- 本轮不是 C011、native54、memcheck、9 audit 或官方六-shape 测量。当前官方轨迹仍只有 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`，目标仍是严格超过 `0.1440` 和内部强目标 `0.1500`。
- 实际设备仍须通过 CUDA import 前的 UUID mask 固定，并在进程中校验 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，SM120/188 SM。没有 counter 就不能声称实测 DRAM、stall、cache hit、active occupancy utilization 或 MFU。

## H21a：资源容量探针与源码审查

R048 实际 W1 为 grid `[576,2,1]`、256 threads、44 registers，独立 NSYS 中 W1 median `254949 ns`，仍是最大阶段。它只证明该阶段重要，不证明 residence 或 register 是原因，更不能解释成 DRAM namespace 的 counter。

在修改任何计算源码之前：

1. 读取实际 device properties；如可用，计算寄存器容量除法，但明确它不是 CUDA occupancy API 结果，更不是 active occupancy utilization。
2. 编译一份**只在 host 增加资源查询 binding**的 R048 副本。`mma_kernel<true/false>`、fragment pack、forward 数据映射和 grid 保持原样。
3. 对真实模板函数调用 `cudaFuncGetAttributes` 与 `cudaOccupancyMaxActiveBlocksPerMultiprocessor(..., 256, 0)`，保存真实 `.cu/.o/.so`、hash、resource 和 SASS。核对其 W1/W2 指令主体与父对象一致，不能声称整个二进制逐字节相同。
4. 资源 API 给出的 theoretical active blocks 是设备与编译资源的理论上限，不是 active CTA counter。W1 实际 kernel 顺序/grid 已由父轮 NSYS 证明，不再仅凭 API 假定它执行了正确计算。

若真实 API 支持把每 SM 的 W1 上限提升到 6，独立 H21b 只改变 W1 编译期 launch-bound/resource 目标（保持 256 threads 和原有 m16n8k16、每 CTA 单链 FP32 accumulation、half-K 数据映射、FP32 partial/finish、W2、combine、真实权重/路由不变）。编译目标及预期寄存器值必须由 H21a 记录确定，不能预先编造。

若 API 不支持该假设，停止同一路线或另行独立登记新方向，不得仅换 variant 名把 R048 重测。若主要证据指向其他更清楚的调度边界，应先保留资源探针结果，不把无关优化包装为同一个变量。

## H21b：若获准修改 W1 编译资源目标，执行准入

- 独立 canonical source、driver、unit、build/module、frozen snapshot、真实对象与 hash。W2 指令必须核对，确保局部编译目的没有无意改变保留的 W2；若改变则重新解释范围而不是补写“单变量”。
- 工程 unit 真实运行且无 skip，覆盖 fragment 坐标、边界 tile、route 0/split 0/1、shared route、动态 ID 改变、输入重算、独立输出 storage、pack 不改变原权重，以及 hidden/down/output。
- H21a 正式数值沿用 seed `42,123,456` 与 `nominal,small_hidden,large_hidden`，C010/reference 与 R049/reference 共 **18 条**，全部 passed、finite、`bad_elements=0` 才计时。工程的 unit 阈值和 18 条均不是 native54。reference/tolerance 不改。

## H21c：计时和失败边界

- seed 2026；每实现每轮 10 warmup + 15 samples，每 sample 前 flush 128 MiB L2，CUDA event median，AB/BA 五轮；保存全部 **150 samples** 和每轮起止 SM/MEM clocks。
- 至少三组起止 clocks 完全相同的有效配对；无效轮次保留，不选择最佳样本、不拼接不同频率窗口。
- 联合门限仍为 **median(R049/C010) <= 0.90** 且 **median(R049) <= 0.350 ms**，两项须同时满足。不能用接近门限或重算 baseline 放行。若沿用共享 JSON key `timing.H16_*`，明确那只是历史兼容字段。
- 失败即保留全部源码、真实对象、log、raw JSON、诊断、证据清单和失败 Dashboard，不创建 C011 或官方分数点。通过 T=1 probe 也不能直接晋级；还需生产候选的 weight identity/version mutation、`_apply`、`load_state_dict`、workspace/stream 语义，再执行 native54、memcheck、9 audit 和独立官方六-shape。

权重字节除以时间仍不是实测 DRAM 带宽；resource/编译成功、unit、局部 kernel duration 均不包装成官方成绩。未经用户授权不 commit、不 push。

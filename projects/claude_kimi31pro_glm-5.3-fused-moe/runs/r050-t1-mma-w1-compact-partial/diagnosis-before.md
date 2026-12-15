# R050 / H22 预登记：W1 compact partial 地址与 epilogue liveness

## 父证据，不重复表述为瓶颈

- R048 已完成 18 条 T=1 数值、五组同频 AB/BA 和 150 samples，median `0.37068799138069153 ms`、时间比 `0.911838778559875`，联合门限失败；不能在本轮沿用为已通过性能。
- R049 的 W1 `--launch_bounds__(256,6)` 编译对象达到 40 regs、CUDA API 理论 6 CTA/SM，但 stack/API local 为 8 B，静态准入失败，未运行 unit、H20a 或 H20b。不能因为四条 stack 指令在 K loop 外就放宽零 spill 条件。
- H21a/W1、H21b/W2 理论 API 上限不是 active occupancy 或 performance counter；没有实测 stall/cache/DRAM/occupancy utilization。当前官方轨迹仍仅 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`。

## H22a：只缩减 W1 partial 地址对 route 的长生命周期依赖

R049 SASS 中 `STL/LDL` 出现在 W1 结束地址区域附近，`route` 在循环前用于真实 expert weight 选择，又在 partial `offset = ((int64)blockIdx.y * 9 + route) * 4096 + local_m + 2*lane` 中用于结尾。此为静态 liveness 线索，不是已量化的 stall。

保留 R049 的 W1 编译目标 6 CTA/SM，只把 First=true 的 partial 写地址改为：

```cpp
float2 part = {c0, c1};
const int offset = blockIdx.y * 9 * 4096 + global_m + 2 * lane;
*reinterpret_cast<float2*>(partial + offset) = part;
```

`global_m = blockIdx.x * 64 + warp * 8 = route * 4096 + local_m`，且所有 route/local/output 都在给定 shape 的界内。该变换逐元素等价，不改 K 分半、m16n8k16、FP32 accumulate 顺序、partial `[2,9,4096]` 布局、finish low+high、SiLU、W2/combine、动态 IDs、真实权重或 workspace 字节。W2 源码分支不改变，编译后仍必须逐指令核对。

## 编译/工程准入

1. 使用真实 `TORCH_CUDA_ARCH_LIST=12.0`/SM120、固定 UUID mask，不能创建多架构 fatbin 冒充同一对象。
2. W1 static/API registers 均不超过已测六 CTA 容量所需的 42，CUDA API 理论 W1 active blocks/SM=6；W1 local/stack/static shared 为 0，全部 kernel stack/local 为 0。W2 指令文本须与已冻结 R048/W2=104 条一致。抵达这些 API 条件不宣称利用率或性能收益。
3. W1 仍有真实 BF16 HMMA、STG 和完整 loop-carried 单 accumulator 链；partial 每一半 K 仍独立写入，finish 无 HMMA，所有 K 和 shared expert 保留。
4. 独立 CUDA/driver/unit、module/build、snapshot/hash、真实 `.o/.so`。unit 须真实 1 test/0 skip，包括 fragment 坐标、half-K low/high、shared/dynamic route、输入重算、输出独立 storage、pack identity、resource API 和 hidden/down/output；工程 `<0.002` 不是官方 tolerance。

## 正式协议与晋级

- 静态准入与 unit 通过才执行 seed 42/123/456 × nominal/small_hidden/large_hidden，C010/reference 与 R050/reference 共 18 条。全部 passed/finite/bad_elements=0 才计时。不修改 reference/tolerance。
- seed 2026，每实现每轮 10 warmup + 15 samples，每 sample 前 flush 128 MiB L2，CUDA event median，AB/BA 五轮，保存全部 150 samples 与逐轮起止 SM/MEM clocks。至少三组起止相同的配对；不删除无效轮、不选最佳样本、不拼接频率窗口。
- 联合门限仍 `median(R050/C010) <=0.90` 且 `median(R050) <=0.350 ms`，两者同时满足。父轮资源事实不构成当前 probe 成绩。
- 即使 T=1 gate 通过也只可评估生产候选；还需 weight identity/version mutation、`_apply`、`load_state_dict`、workspace/stream 语义、native54、memcheck、9 audit 及独立官方六-shape。否则不创建 C011，不增加官方轨迹点。
- 失败保留全部源、对象、hash、log 和诊断，登记真实 Dashboard。无新外部 trace 或知识卡使用，不 commit/push。

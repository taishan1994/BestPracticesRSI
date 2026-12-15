# R044 诊断闭环：T=1 数值通过，单 warp packed-BF16 GEMV 速度门禁失败

## 结论

**H16a 通过，H16b 失败。本具体探针不晋级 C011，没有完整54、memcheck、9 audit、
官方六shape或新trajectory点。** 官方最佳仍为C010 `peak_fraction=0.0967`，未达到严格超过
0.1440/0.1500的目标。

最终有效原始报告是 `probe-v6.json`，不是早期的driver错误报告。18条T=1真实数值记录
（seed42/123/456 × nominal/small_hidden/large_hidden × C010/GEMV）全部通过且finite。
GEMV的九条记录bad_elements均为0，max_abs为1.9073486328125e-06 / 0.015625 /
1.0或2.0；checker和excess使用同一个经 `tolerance_for_dtype` 展开的有效容差，没有修改
官方判据、输入缩放、权重、真实路由或shared expert。

## 同频配对结果

同一GPU的相同输入和C010 packed BF16 tensors，seed2026，单实现10 warmup + 15 samples，
每个sample前128MiB flush，CUDA event计时，AB/BA共五轮。报告保留每轮150个sample
（2实现×5轮×15），没有把最小值当median。

| round | 配对SM/MHz、MEM/MHz | valid | C010 median ms | GEMV median ms |
| --- | --- | --- | --- | --- |
| 0 | 2272/12481 → 2265/12481 | 否 | 0.423936 | 0.822272 |
| 1 | 2265/12481 → 2265/12481 | 是 | 0.406528 | 0.821248 |
| 2 | 2280/12481 → 2280/12481 | 是 | 0.431104 | 0.822272 |
| 3 | 2280/12481 → 2280/12481 | 是 | 0.405504 | 0.821248 |
| 4 | 2280/12481 → 2280/12481 | 是 | 0.432128 | 0.822272 |

有效轮4/5，满足“至少3个有效配对”的测量条件。由有效轮的逐轮median再取median：

- C010：`0.4188160002231598 ms`。
- GEMV：`0.8217599987983704 ms`，未达到 `≤0.350 ms`。
- GEMV/C010：`1.9621026855719645`，未达到 `≤0.90`。
- C010相对GEMV的吞吐比：`0.5096573218890906`，即此实现约慢1.962倍，不是收益。
- 452,984,832 B选中权重逻辑字节除以median为 `551.237383984 GB/s`。这是逻辑权重的
  算术比值，不是DRAM counter，也不等于只有这些全局读/缓存行为。

第0轮因SM clock不相等排除，不从未同频窗口拼凑speedup。其余有效轮中C010自身随
AB/BA位置和相邻窗口有变化，仍按预注册取所有有效配对median，没有选择最好子集。报告
`passed=false`、`timing.H16_speed_passed=false`，launcher真实exit 1；`completed`只表示
这轮实验流程完整，不表示性能通过。

## 五向瓶颈定位

### 调度

9条route（8 routed + 1 shared）全部计算，W1输出4096个gate/up列，W2输出4096列。
每256原始矩阵输出一个block，共144个block；每block只有一个32-thread warp，每lane
8个相邻输出及8个FP32 accumulator。没有跳过矩阵或减少top-k。这个形状专用实现不等于
通用T>1 GEMM优化。

### 计算

W1/W2均是显式FP32 dot-product，不使用native S8或BF16 tensor-core MMA。W1先做gate/up
BF16 round-trip，再FP32 SiLU*up和BF16 hidden round-trip，W2输出BF16 down，combine
保持shared先加、再routed八路的FP32顺序。实测对象W1/W2分别42/43 registers、STACK=0、
LOCAL=0，combine 37 registers、SHARED=1056、无LOCAL。`resource-usage-v1.txt`是找不到
cuobjdump时的空stub；有效证据为 `resource-usage-v2.txt`。

### 访存

每lane每个K读取16 B真实 `[K,M]` BF16权重，warp在M方向覆盖512 B，input广播。选中权重
未被量化或替换，output也不是缓存答案。尽管逻辑带宽只有约0.551 TB/s，未测DRAM总量、
L2命中、sectors、stalls或分kernel时间，故不把这轮纯逻辑比值包装为“已达硬件带宽上限”。
144个单warp block及固定K方向的长依赖流水是当前具体调度的待查点，不是已证实的DRAM瓶颈。

### 通信

单实体GPU UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`。launcher的 `--env`在子进程
导入CUDA前mask一个设备，driver核对其UUID；没有多卡、EP、NVLink或通信优化。

### 重叠

同一stream依次执行W1、W2、combine，顺序由真实数据依赖决定，没有宣称kernel重叠。
forward事件含三次launch、输出分配和combine；未单独测得Gemm/epilogue时间，不把0.821760 ms
全归因于某一种stall。W1→W2真实链路及所有选中权重均执行。

## 预检自身修正与证据范围

v1/v2/v4/v5的编译目录、命令行、init接口和嵌套tolerance报告错误全保留；这些文件没有
有效九组合或timing，不解释为GPU数值/性能结论。`probe-v6`才是最终正式探针。
GPU小回归验证了动态expert IDs（含重复IDs）、解交织gate/up、hidden/down中间值、combine、
修改输入后重算和输出storage独立；其局部误差界限不是官方容差。后续driver离线回归还
覆盖三种case有效tolerance、正确输出通过及人为偏移必须失败。`unit-tests-v4/v5`分别保留
helper名称错误和测试对FP32展示精度要求过窄的问题，`unit-tests-v6`两项实际通过。
这些都只验证探针，不替代最终18条实际case。

`probe-v6`记录并冻结了运行driver的SHA256；`t1_packed_gemv_probe-v6.py`保存当时完整源。
CUDA源在第一次构建后未修改；hash与对象/SO列在 `evidence-manifest.json`。
C010/reference/benchmark、R030/R032/R035和其它项目未修改。不使用其他模型或网站的优化trace。

## 关闭范围与下一步

关闭的是 **每256输出仅一个32-thread warp、每lane八输出、FP32标量累加的T=1 [K,M] GEMV
这一具体实现**，不是“全部N=1专用GEMV都无效”的证明，也不是对整个BF16路线的否定。
若继续，必须以新的预登记改变实际warp/lane工作量或数据依赖，重新通过同一数值和同频配对
门禁；不能通过改General T>1配置、选择时钟窗口、缩短warmup或减少真实work来把这轮
失败写成晋级。即使新T=1路径成功，其单shape贡献也不能独自证明最终0.1440/0.1500目标可达。

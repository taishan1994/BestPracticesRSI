# R047 diagnosis-after：W1双FP32累加链数值通过，绝对门限仍失败

## 结论与封存对象

本轮是shape-isolated T=1探针，不是C011或官方六shape候选。H19a通过，H19b失败；
**不晋级，不新增official trajectory点，不降低0.350ms绝对门限**。

主CUDA为 `benchmarks/tools/t1_packed_mma_ilp2_probe.cu`，SHA256
`c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575`。
主driver SHA256为 `b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53`。
正式probe的 `.o`/`.so` SHA256分别为
`7004d96ce6d3822710a113190a2cbff345c3ab8c2817a9767cc7cd26b114472e`
和 `48b39244049a73ab515c4bac3d43c040f88acbd8e6eb7347aedc5535996e17e5`。
对象路径、hash和资源记录见 `probe-build-result-v1.json`；证据清单将直接读取并再次
校验这些字段，避免手工转述错误。

`probe-v1.json` SHA256为
`3e591302356597fac664bd5500a8d6a7fb44891b1bd2687d7bbd2822c454eda3`，原始日志SHA256为
`57e3639479b156d6eb4c79776cb1b7e3dcf3458b0e5b8c32da81834bf512adcc`。完整18条数值、
150个时间样本、时钟和实际launcher退出码均保留在这些原始文件及evidence manifest中。

| H19实测项 | 数值 |
|---|---:|
| 数值records（C010/R047各9） | 18/18通过且finite |
| R047 records | 9/9，bad_elements=0 |
| nominal R047最大绝对误差 | 0.015625 |
| small_hidden R047最大绝对误差 | 0.0000019073486328125 |
| large_hidden R047最大绝对误差 | 2.0，在原relative tolerance范围内 |
| AB/BA配对 | 4/5组边界时钟相同，满足有效配对≥3 |
| 排除轮次 | round 1，SM 2362→2392MHz；样本仍全部保留 |
| C010正式配对median | 0.4183039963245392ms |
| R047正式配对median | 0.3686400055885315ms |
| R047/C010时间比 | 0.8812729709197515，≤0.90通过 |
| C010/R047 speedup | 1.1347221950496649，仅本T=1同协议配对 |
| 绝对门限 | 0.3686400055885315 > 0.350ms，失败 |
| 距绝对门限 | 0.0186400055885315ms |
| Launcher真实exit code | 1，fail-fast阻断晋级 |

R047与R046的probe median数值相同，但两轮正式配对时钟窗口不同，不能据此宣称R047
相对R046有改进、无变化或退步。下一轮必须独立测量，不能拼接两轮baseline或时钟。

## 1. 调度分析

仍是576个block、256 threads和8个warp；每warp负责同一route的8个原始输出列。
W1仅把交错的16-wide K tile放到两组独立FP32 accumulator，最终FP32相加；W2与combine
保持原数学工作。每个K tile均执行，没有通过双链跳过任何K、route、expert或权重。

unit对象的实际SASS已核实存在两条独立链 `[6,4,2,0]` 和 `[7,5,3,1]`。SASS寄存器名复用
不是额外独立链，因此解析时按最近的destination写回追踪C producer，而不是把相同寄存器名
直接看成独立数据。正式probe的完整SASS字节与unit对象的一致，W1为42 registers，W2为40，
combine为37；W1无stack/local spills。见 `sass-analysis-unit-v2.json`、`sass-probe-v1.txt`
和 `resource-usage-probe-v1.txt`。

这证明实际生成了目标调度，不证明存在已实测的stall，也不意味着只改C++ accumulator名字
就可提高速度。双链实现的绝对门限失败已关闭此具体的warp内交错方案，不再仅换variant名重试。

## 2. 计算分析

仍执行 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`，实际SASS含
`HMMA.16816.F32.BF16`。A只有一行真实输入，其余15行为零；这些padding不是有效token，
也不是有效工作量的依据。W1完整K=4096、W2完整K=2048，8条动态routed experts和shared
expert的BF16权重均实际读取并进入MMA。

W1链内FP32累加，两个链在末尾FP32相加，然后保持原gate/up分别BF16 round-trip、FP32
SiLU*up、BF16 hidden、FP32 W2 accumulation、BF16 down和真实九路combine。求和顺序与
R046不同，不预先宣称逐位相等。独立profile在固定输入下 `bitwise_equal_c010=false`，但
profile guard仍通过、finite且bad_elements=0；该guard不是新增H19计时。

正式九组合沿用原nominal、small_hidden和large_hidden tolerance。18条记录不等于完整
native六shape×三seed×三stress共54组合。unit中的0.002阈值仅是工程检查，不能替代官方
tolerance或任一速度门限。

## 3. 访存分析

weight-only preprocessing与原packed数值保持分离，只做BF16 fragment permutation，不做
量化、删减、answer cache或在timed forward内重排。所有selected routed/shared权重仍进入
实际GEMM；逻辑selected BF16权重共452984832 B。

| R047限定NSYS窗口 | W1 MMA | W2 MMA | combine |
|---|---:|---:|---:|
| count | 10 | 10 | 10 |
| duration median | 255460.5ns | 99554ns | 4560ns |
| min–max | 254853–256100ns | 99490–99938ns | 4480–4640ns |
| 逻辑权重字节/call | 301989888 B | 150994944 B | 不适用 |
| 逻辑字节/过程时间 | 1.182139266E12 B/s | 1.516713984E12 B/s | 不适用 |

十个target kernel duration之和的median为359526ns，first-W1到combine-end的median为
360134ns。两者都是独立NSYS诊断，不是正式CUDA-event结果，也不能跨时钟窗口改写成
“已节省了某个纳秒数”。W1仍是主要阶段，但是否受DRAM、cache、latency、warp issue或组合
因素影响仍不能仅凭这些duration确定。

上述逻辑字节率是源级权重字节÷kernel duration，不是DRAM、sector、L2 hit或cache counter。
R046已在同一实体GPU实际遇到 `ERR_NVGPUCTRPERM`；R047没有取得counter，不能报告伪造的
显存带宽、stall、occupancy utilization、MFU或硬件效率。NSYS十次调用的边界时钟全部
`[2272,12481]MHz`且call内相同；它不替代正式四组有效配对，也不代表已锁定频率。

## 4. 通信与host边界

实际设备为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，同一UUID mask和实体验证。
没有NCCL、跨卡collective、网络或把router IDs取回CPU的调度改动。真实expert IDs和weights
在GPU hot path读取；weight fragment cache只用于weight-only排列，未来若集成必须独立验证
mutation/version/stream语义。

每个forward发生W1、W2和combine一次，NVTX CPU range在异步GPU完成前结束，不能当成
CUDA-event elapsed time。参数检查、输出allocation、Python/C++边界和launch的完整host
开销未被独立分解，不能把所有event与kernel差距简化为单一CPU瓶颈。

## 5. 重叠分析

W1→W2→combine在同一stream，有真实数据依赖；不并行重算weight pack、不省略intermediate。
workspace仍是9×2048 BF16 hidden及9×4096 BF16 down，共110592B。combine只约4.56µs，
不是当前剩余18.64µs门限缺口的充分解释；不应仅优化combine就宣称过绝对门限。

十次kernel duration sum与span的median差为608ns，只说明此profile中kernel间GPU gap
不是主要缺口。它不量化host开销，也不代替下一轮CUDA-event配对。没有已验证的异步重叠
性能收益，不能把理论可共享的load阶段算成已重叠工作。

## 辅助错误与修正：不伪装成实验失败或成功

- unit-v1 launcher从JSON顶层取 `timing_started`，实际字段位于 `contract`；在CUDA import、
  编译、unit、forward和timing前发生 `KeyError`。保留v1脚本/stop sidecar，使用独立v2
  build和日志后真实执行 `Ran 1 test in 54.120s`、`OK`、exit 0、无skip。
- SASS前驱解析起初遇到寄存器重命名引起的多个历史同名写回；改用最近的C producer而非
  第一个同名寄存器，形成已保存的两条独立链。早期资源文件路径假定错误在输出前停止，
  随后使用实际存在的R046 `resource-usage-unit-v3.txt`。这些解析错误不是GPU数值失败。
- profile源生成的替换计数guard在第一次错误计数时停止，未覆盖R046源；修正后生成独立
  R047 driver和source audit。实际NSYS采集退出码0，十次标记forward全部捕获。
- v1 profile parser在只读SQL检查完成后，因生成脚本删除了父脚本末尾而没有写JSON或打印；
  其退出码为0、日志为0B，但仍不能视为有可读取结果。保留v1源、日志及sidecar，将真正缺失的
  persistence步骤补入独立 `parse-profile-v2.py`，以新的日志和JSON输出重新读取同一SQLite。
  v2已实际保存所有十次结果，其self-hash和raw hashes均一并校验。
- 早期辅助冻结命令中的占位变量/正则转义错误在对应输出前停止；随后用明确保存的脚本完成
  源快照、对象、resource和hash核验。这些不改变unit、18条数值或任何正式timing样本。

## 下一假设及排他边界

下一假设H20：不再增加warp内accumulator链，而只改变W1的跨CTA K分块。把完整K=4096
分为真实的两半，由两个CTA分别执行完整BF16 MMA和对应权重读取，输出FP32 partial；
随后由独立kernel按固定顺序合并两半，并执行原gate/up、SiLU及BF16 hidden。W2、combine、
路由、top-k、shared expert、BF16 fragment layout和所有真实工作均保持；这改变FP32求和
顺序，必须重新做unit和18条正式数值，不宣称与R046/R047逐位相同。

该方向来自本轮实际grid/phase/SASS，而不是已测得的occupancy/stall counter。额外partial和
finalize也会增加workspace及kernel launch，预期收益不能当作已测收益。新实验必须先独立
源码、unit、对象及源码/SASS核验，再执行同一C010、同一输入数值来源下五轮AB/BA、每实现
10 warmup+15 samples、每sample 128MiB L2 flush和CUDA event。有效配对至少三组，全部
150样本留存；仍须**同时**满足时间比≤0.90和R的新median≤0.350ms，不因接近而放宽。
任何门禁失败都不创建C011。即使未来通过，也仍需完整native54、memcheck、9 audit及独立
官方六shape确认，不能由T=1推定超过0.1440或0.1500。

未读取或使用网站或其他模型优化trace，只使用本项目记录、本机源码和实际编译对象。
没有新增官方peak_fraction，没有commit或push；官方最佳仍为C010的0.0967。

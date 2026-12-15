# R046 diagnosis-after：真实BF16 MMA数值通过，联合速度门禁失败

## 结论与封存对象

本轮为shape-isolated T=1探针，不是C011或官方六shape候选。H18a通过，H18b失败，
**不晋级，不新增official trajectory点**。没有放宽数值、速度或预注册绝对门限。

有效主源为 `benchmarks/tools/t1_packed_mma_probe.cu`，SHA256
`28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311`。
主driver SHA256为 `99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994`；主
`.o`/`.so`分别为 `0567a4d42730d9ac5a57133e14d419645272956800b5cbc75e30c3b6b3642333`
和 `f3d958f9a5a23dac663102e01663d1351ee459307a1c0f8edf5a00501f99f3f0`。
`probe-v1.json`/`.log`保留原始150个时间样本与18条数值记录；未覆盖v1停止、v2 shape失败或
v3通过的对象。完整解析见 `profile-analysis-v1.json` 和 `evidence-manifest-v1.json`。

| H18实测项 | 数值 |
|---|---:|
| 数值records（C010/MMA各9） | 18/18通过且finite |
| MMA records | 9/9，bad_elements=0 |
| nominal MMA最大绝对误差 | 0.015625 |
| small_hidden最大绝对误差 | 0.0000019073486328125 |
| large_hidden最大绝对误差 | 1或2，与原BF16 relative tolerance相符 |
| 同频有效AB/BA | 5/5，十组边界均[2422,12481]MHz |
| C010正式配对median | 0.42905598878860474ms |
| MMA正式配对median | 0.3686400055885315ms |
| MMA/C010时间比 | 0.8591885796288463，≤0.90通过 |
| baseline/MMA时间speedup | 1.1638888408316388，仅本T=1同协议配对 |
| 联合绝对门限 | 0.3686400055885315 > 0.350ms，失败 |
| 距联合绝对门限 | 0.0186400055885315ms |
| Launcher真实exit code | 1（预期地阻断晋级） |

只关闭了当前单accumulator MMA/fragment实现，不推定所有tensor-core路线或所有shape失败。
即使未来某个T=1后版过门禁，仍须完成原生full54、memcheck、9 audit和原六shape评测。

## 1. 调度分析

576个block、256 threads、8个独立warp；每warp负责同一route的8个原始输出列，共64列/
block，block不跨route。九条route的shared/routed IDs、W1/W2及combine均真实执行，不
跨warp reduction，不缓存输入答案；weight-only fragment pack在计时前完成。

NSYS通过NVTX范围中的runtime correlation ID连接GPU records，确认10次标记forward各含
`mma_kernel<true>`、`mma_kernel<false>`和`combine_one`一次；另有10次L2 flush。
W1/W2都是grid576/block256；combine是grid1/block256。主SASS的这四条W1展宽HMMA为
`R16→R12→R8→R20`并最终回边复用，寄存器重命名没有打断数学accumulator依赖。下一轮可
针对该真实结构做交错的独立K-chain实验，但不是仅把标量lane/warp数重新命名。

## 2. 计算分析

执行原生 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`，主对象SASS含
`HMMA.16816.F32.BF16`。A只有真实首行，15行补零，不把padding算成有效token；全部实际选中
BF16权重都进入MMA，W1循环K=4096、W2循环K=2048。FP32累加后再按原gate/up split做BF16
round-trip、FP32 SiLU*up、BF16 hidden、FP32 W2 accumulation和BF16 down。

单accumulator内每次16-wide K tile依赖前一次结果。这是围绕`mma_bf16`寄存器ABI的具体实现
事实，不是已从NCU得到的stall定论。正式相对加速不能代替联合绝对性能门禁，也不能推广
成MFU、官方TFLOP/s或overall peak_fraction。split后的数值顺序必须重新验证。

## 3. 访存分析

R046从相同C010 `[K,M]`权重做确定性的 `[E/1,M/8,K/16,32,4]` BF16 fragment permutation，
不减少、量化或跳过权重。每个逻辑fragment 128个BF16值均保留，原storage保持C010可用。

| NSYS限定窗口 | W1 MMA | W2 MMA | combine |
|---|---:|---:|---:|
| count | 10 | 10 | 10 |
| duration median | 255333ns | 99650ns | 4544ns |
| min–max | 254341–255589ns | 99394–100034ns | 4480–4640ns |
| 逻辑权重字节/call | 301989888 B | 150994944 B | 不适用 |
| 逻辑字节/过程时间 | 1.182729565E12 B/s | 1.515252825E12 B/s | 不适用 |

10次target kernel duration之和的median为359399ns，first-W1到combine-end的median为
359975ns，这两个统计都不是CUDA-event median。combine只约4.5µs，剩余空间应优先在W1
寻找，而不是假定shared/routed combine足以解释所有开销。

这些字节率只是**逻辑选中权重字节/时间**的源级算术，不是DRAM、sector或cache counter。
NCU实际返回 `ERR_NVGPUCTRPERM`，没有counter权限，不能声称已证明显存饱和、给定cache
hit/stall/occupancy或MFU。NSYS profile前9次clock为[2280,12481]MHz，最后一次为
[2272,12481]；call内前后相等，但不等于正式五轮的2422MHz，绝不替换正式median或报表。

## 4. 通信与host边界

单实体GPU UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，没有NCCL、网络、
跨卡collective或PCIe路由调度项。router IDs/weights由真实输入在GPU读取，未把expert IDs
取回hot path进行CPU调度。C++参数检查、输出allocation及enqueue的完整host成本未被NSYS
独立分解，故保留unknown；不能把profile GPU gap推断成所有CPU开销，也不能省略output allocation。

## 5. 重叠分析

W1→W2→combine按stream存在真实数据依赖，运行不并行重建packing或跳掉intermediate。
workspace完整保留9×2048 BF16 hidden和9×4096 BF16 down，共110592B。NSYS target sum与
span的median相差576ns，说明此诊断中kernel之间GPU gap不是主要18.64µs剩余缺口；但不是
独立CUDA-event复测，不跨频率计算“修复了多少”。
NVTX range在异步GPU完成前结束，不能把CPU range duration当成forward elapsed time。

## 缺陷、修正及无实验状态

- 草稿v1曾错置K-half/N lane；首次case前按本地CUTLASS ABI修正。草稿无case、timing。
- 草稿v2曾把含route的 `global_m/8` 用于expert内fragment tile；在0 case/0 timing时停止。
  `unit-v1.log`为0B、exit_code=null，编译stage没有forward/object，未伪写完成。
- v2实际pack shape为 `[256,512,256,8,4,2,2]`，在测试line53 shape assertion失败；MMA
  forward未调用。这是对齐flatten contract的错误，不是数值或性能失败。补显式reshape
  `[E/1,M/8,K/16,32,4]`后v3实际运行1 test/52.343s/OK/exit0。
- v1的task-stop检查脚本曾匹配自身命令行，修正实际可执行名检查后才保存stop sidecar，不把
  检查脚本错误当成GPU残留worker。
- 首次SASS附档的shell PATH没有`cuobjdump`，未产出SASS文件；改为本机
  `/usr/local/cuda-13.2/bin/cuobjdump`后保存完整主对象反汇编及W1节选，不改原对象。

## 下一假设及排他边界

下一步只针对W1形成两个独立FP32 K链：交错16-wide K tile分别累加，结束FP32相加；
Bf16 A/weight、所有真实路由/权重、N=1 padding、B fragment layout、block/warp分工、W2与
combine保持不变。W2时长和逻辑权重字节率明显较接近可用实测stream参照，W1占主要GPU
duration且存在展开后的串行accumulator环，所以优先隔离这一单变量。

这是**待验证假设**，没有用NCU宣称stall已通过实测确定。新实现必须先有独立source、build、
unit、源码/SASS和真实18条数值，再做新5轮同频AB/BA。仍须同时满足时间比≤0.90和
median≤0.350ms；不能因接近门槛而放宽，不把任何分支或探针数字注册成official score。
若该独立W1实现仍失败，只关闭此具体顺序/依赖结构，不以换variant名复活R044/R045或量化
禁区。全局任务目标仍严格超过0.1440/0.1500，官方最佳仍为C010 0.0967。

未读取、使用或模仿网站或其他模型优化trace；仅复用本项目真实候选和本地CUTLASS 4.3.5。
没有commit或push。

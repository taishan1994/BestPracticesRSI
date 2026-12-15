# R045 诊断闭环：四独立warp改善有限，仍拒绝标量T=1 GEMV

## 结果与范围

**修正版的H17a通过、H17b失败；没有C011、官方分数或trajectory新点。** 官方最佳仍是C010 0.0967。

有效最终原始报告是 `probe-v2.json`。9组真实T=1 case × C010/GEMV共18条全部通过、finite，
九条GEMV的bad elements全为0。输入seed42/123/456、输入scale及官方tolerance均未改变，全部
动态route、shared、W1/W2和输出均实际执行。原始150个逐sample时间保存在JSON，未选择min。

| 项 | 有效配对聚合值 |
| --- | --- |
| C010逐轮median的median | 0.4198399931192398 ms |
| 新GEMV | 0.7628800272941589 ms |
| GEMV/C010 | 1.8170732655225903 |
| 有效同频配对 | 4/5 |
| 选中权重逻辑字节/时间 | 593.782529091 GB/s |

round0的SM/MEM为2400/12481→2392/12481，排除；round1/2为2392/12481，
round3/4为2287/12481，四组前后相等。有效轮GEMV/C010之比仍接近1.8，未达到0.90；
绝对GEMV时间也远高于0.350ms。launcher真实exit 1，流程completed不是门禁passed。
相对R044同协议0.821760ms，新proto缩短约7.17%，但这既不是官方收益，也远未达到晋级条件。

## v1算术错误的独立封存

第一版在case或timing前发现grid错误：128 threads、每lane四输出覆盖512而非256个原始输出，
原256常量让同一512区间被两个256 block重复计算。TaskStop时 `probe-v1.json`仍running、
0 case、`timing={}`；没有从该错版读取速度或推出GPU数值结论。旧源、对象及resource-v1按原
hash保存在run中，sidecar记录了外部停止，不伪写完成状态。
修订版明确512 outputs/72 blocks/128 threads，每warp128输出、每lane四输出，并加入
`static_assert(outputs == threads*4)`与route不跨block断言。driver元数据同步纠正。
新源和新build执行从零开始的18条数值和五轮配对；这次修错改变了grid，不是放宽门限。

## 五向分析

### 调度

72个block，每block四个独立32-thread warp，9条route各8个block；每个block覆盖512个
原始列。线程映射 `global_m + threadIdx.x*4` 完整覆盖且不重复，每个权重和activation只参与
其真实route一次。每warp四个lane内独立累加器，不需要跨warp reduction。
设备实测188 SM、L2 128 MiB、SM120；这些是调度范围事实，未测SM active/stall，因此不把72
个block直接等同于仅38%硬件利用率并据此归因。

### 计算

与R044相同，W1/W2为显式FP32标量dot-product，未使用BF16 tensor-core、INT8或activation
量化。每lane K方向的live accumulator由8减为4。W1 gate/up BF16 round-trip、SiLU*up、
W2 BF16 down以及shared-first + routed加权combine未变。资源v2的W2/W1为28/29寄存器，
STACK=0、LOCAL=0，旧错版resource-v1相似的寄存器数不证明其调度正确。
减少lane工作量后的中位数仍为0.762880ms，4 warp/4 accumulator本身没有解决主要瓶颈。

### 访存

每lane每K读取uint2四份BF16权重，每warp在连续M方向256B，每block四个warp共同覆盖1016的
两个原始矩阵行区间；store按packed gate/up交错对写一半hidden或完整down，不复读输出。
选中权重逻辑字节仍为452,984,832 B，0.594TB/s只由450MB左右逻辑量除以事件median得到。
未测DRAM bytes、sectors、cache hit或memory chart。不能用它宣称达硬限，也不能将下降7.17%
解释成确定cache原因。下一次若改变path，必须让B fragment地址及全局读取调度本身可审计。

### 通信

单实体GPU由launcher按UUID mask，driver核对UUID；没有EP/NVLink/跨卡通信或新数据交换。

### 重叠

同一stream W1→W2→combine顺序执行。没有发起不同stream的overlap，三次launch、output
allocation、metadata均包含在forward事件；尚无分kernel profiling，所以不能把所有时间分配给
某一个loop或combine。W1/W2数据依赖真实存在，没有用不相关probe计时替代完整forward。

## 关闭和下一轮技术差异

关闭 **R044单warp/lane8和R045四独立warp/lane4这两种直接[K,M]标量GEMV配置**，不是证明
任何N=1 tensor-core算法都无效。继续用同样标量loop换warp数/swizzle的预期收益不足以越过0.35ms。

下一轮尝试真正BF16 m16n8k16 tensor-core N=1：保留BF16 activation/weight及FP32 accumulation，
以真实首行输入、其余A行补零来适配M=1；通过不改变权重数值的preload fragment permutation改进
B布局，读取全部选中8-route + shared权重，完成实际W1/W2和combine。该路径不是R042/R043的
量化复活，必须独立通过九组合及同频配对，且 preprocess、unused A rows、额外hardware MMA工作
都要显式披露。后续晋级候选仍需54、memcheck、9audit和原始官方六shape。

R044 driver/原始结果、C010/reference/benchmark和其他项目未修改。R045共用driver的最终运行
源已保存为 `t1_packed_gemv_probe-v2.py`，hash保存在报告中。没有commit/push，没有使用网站
或其他模型的优化trace。

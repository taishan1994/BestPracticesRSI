# R20 前诊断：由实际BMM和标量访问开销到具体的受限分支

## 待优化问题与数据出处

在接受的R12已有 **全局原生8.46%**（原检PASS）的基础上，直接需要提升的是两种中张量中的真实专家矩阵过程，而不是把准备期/验证器延时冒入steady state。

**T=512**下对**原始BF16输入与所有真正权重的分组expert GEMM**实测分段：
- metadata+pack 0.454592ms；
- routed gate/down/scatter 9.113280ms；
- shared expert 0.130624ms；
- 完整forward 9.820352ms；
- 另一次独立分段gate_up BMM **5.902752ms**、down BMM **3.000416ms**；
- weighted scatter约0.182880ms、swiglu约0.139936ms。

阶段计时用于**归因**而不冒充完整全形状分数。此前的原理单位"一种grouped kernel或称WMMA/tightM"没有自动表示该部分更少总体GPU指令能更有效。

## R11的能与不能

R11的每expert actual-M CUTLASS在真实原始数千token/中等token具有数学上合格的路径（development reference对账合格），使用原始BF16表、正确row offsets/source_flat、共享专家及FP32加权累加。
但是旧R11的T512/1000和R7比较没有稳定的整体改善，并未晋级。

`runs/r11/profile-t512.log`（真实R11、当前T512任务参数，非现成模型trace）显示这一次真实forward的两个CUTLASS grouped GEMM共 **8.666ms**，在所含CUDA时间主体中占优；因此**核心kernel本身仍是关键瓶颈**。单凭减少padding、修改schedule或说会减除`pointer构造`, 无法盗充global计分。

其CPU profile内，嵌套`aten::select`以及`aten::item`的大量每expert处理（每个成员一次attached Dynamic Meta Set) 中，可观察到与替换下述loop直接相关的真正host-side访问渠道：
```
experts[e] = active_cpu[e].item<int64_t>();
rows[e] = counts_cpu[e].item<int32_t>();
```
此项可以改变为没有逐元素PyTorch标量转换的、读取同一份CPU tensor buffer内的原始指针。

但是**profile的CPU总体/活动buffer开销包含profile干扰，不能当作实际无前插桩forward时间**。必须以原冻结的CUDA-event time_fn和明确同频A/B，而不是profiler CPU框总和来决定是否值得合并入新候选。

## 不可继续沿用的负例

1. 不完整source/dims/owner映射/未验收的小WMMA ${typedef}$：不可由一个整数cell或单expert通过推断full MoE正确、能赢。
2. 只对counts分组、每个expert小M、自动有速度增益：局部的offset装配导致输出不符合参考，而把weight子集 [owner] 重新物化成大表还会消耗远大于减少padding能带来收益的时间。
3. **R18的control**在保留全局source/valid后差值合法（bad=0，max=0.015625），但two-group full-forward **27.772575ms vs 原R12约9.80ms**，说明该调度/访问布局不该用作可晋升解。
4. R18B把大的_routed权重 contiguous转置替为raw view，数学diff可过，matched单点 并未获得相应整体 利， 且三对限频仍**未得正向global性能证明**。
5. R17中T maxM从16位组粒度改8组，后原生六形状为**8.44%，原检PASS但不高于R12 8.46%**，不得借一类形状微小优势替 代真正整体改进。

## 候选的具体选择为何不是单纯more/M分组

R19仅对这段已经数值合法的CUTLASS path修改**CPU元数据取读**，不改变owner/stride/K、原始BF16 weight input或scatter加权语义，并保留small token的R12四warp down。记录整体forward的实际结果：T512确有约3%改善；T1000却反向约1.4–1.6%变差。

所以R20的论题只有：**不把相同M/exp减少强推进大区间、而让在其有效_shape的改善与R12其它已有有效点组合。** 通过同频 配对、全形状原版检查及原生全局geomean三重过关后，才可称其整体提升；当前单独test单kernel并不在假宣判全局提升。

## 五个方向

- **调度/计算**：两个grouped expert GEMM主导总体时间，改host标量访问只能帮忙外围。需要在真实全forward测量里确认该 变化有正向，不把less FLOP直接看为结果。
- **访存**：raw BF16 expert表的都驻地访问是主要物理约束；subgroup会导致weight subset copy，必须作为多半否决方案而不是减 少元素的遮羞布。
- **正确性路由**：local offset重建与原始source/order界的对应不可丢；保留R12完整source_flat/valid和M max range的抵抗才真正便于分离问题。
- **同步/重叠**：多线程wait profile仅归因，不把每个cudaStreamSynchronize合计当可削减时间。CPU activity buffer也不怀 疑显著legacy score；需要干净timed window与compare。
- **通信/指标**：本项目单卡冻结GPU6，非空ggserved跨卡通信。关注的是每个冷L2 CUDA event期的完整forward中 位时间以及整体六形状geomean，三seed加权/压力检查先于原生评分。

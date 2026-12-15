# R043 诊断闭环：W8A8 数值门禁失败，停止双 S8 路线

## 结论与证据范围

**H13 失败，H14 未执行。没有 C011、没有候选、没有官方六-shape 分数。**
当前官方最佳仍为 C010 `peak_fraction=0.0967`，未严格超过 0.1440/0.1500。

主模式在已收集的 11 条正式 token 数 `large_hidden` case 中 0/11 通过。预登记规定
任一失败即停止双 S8 路径，所以主模式第一次失败时已可否决；实际继续到 32/36 条诊断
记录后以 TaskStop `btbolapt9` 停止余下收集。这样既保留更多隔离证据，也避免在结论已确定
后继续占用 GPU。停止发生于 seed=456、T8192 的 W2-only 之前；raw `h13-v1.json` 仍是停止
时的 `status=running`，不是完成的 36-case 报告。独立 `h13-v1-stop.json` 记录外部停止时间、
任务 ID、32条 checkpoint 及 hash；launcher metadata 未被改写成 exit 0。

- 双 A8 主模式：11 条，0 通过；总 bad_elements=1,784,842；最大 max_excess=4.204297；
  最大 max_abs=6.125。seed42/T512第一条已失败：bad=27696/2097152、max_abs=5.5。
- W1-only A8：11 条，0 通过；单独 A8 引入显著误差，不能用W2精度裕量掩盖。
- W2-only A8：10 条，0 通过；两次 GEMM 都有独立失败，不支持把责任归给某单一矩阵。
- 所有已完成输出 finite，但 finite 不是正确性。原容差 `atol=1.5,rtol=0.05` 和输入 scale=8.0
  未更改，没有筛掉失败 seed/token。

权重复用冻结的 R030/R032/R035，采用 R035 的 W1 INT8+rb3/W2 INT8-high/shared精确BF16。
轮次只增加逐 token、逐128-K block的activation A8；量化后decode为BF16，再做FP32矩阵乘，
隔离activation误差。因此本报告并不能证明原生S8 MMA的partial-rescale数值或性能；它否决了
这条双S8设计必须具备的activation表示。

## 预检自身的修正

`unit-tests-v1.log` 保留六项中两项失败、两项错误：小fixture的第二维不满足128-K block、
scale断言错误地把BF16舍入值当十进制精确值，以及R035 hash常量与实际冻结hash不一致。
修正维度/scale/hash后，`unit-tests-v2.log` 暴露两个fixture缺少H属性，补齐H并保留H128/I128/
top_k1控制。`unit-tests-v3.log` 六项全部通过，覆盖zero block、独立block scale、输入拒绝、
R035 frozen hash、E=0 shared零权重三模式以及原R035零权重控制。自测通过不替代GPU H13，
正式H13的结果仍为失败。冻结R030/R032/R035及官方reference未修改。

## 五向瓶颈定位

### 调度

每个mode、seed与token仍构造全部实际路由并覆盖每个出现的expert和shared；W1/W2循环执行实际
FP32矩阵乘，输出按原九路顺序FP32 combine。没有用部分case通过替代主模式，也没有因提前终止
补造未完成记录。调度使完整36矩阵未跑完，是不可忽略的覆盖缺口；但反例足以拒绝任一失败
即停止的数值门禁。

### 计算

A8动态范围只有±127整数级，两个W1/W2分别量化都有独立的allclose反例。W1-only与W2-only的
同时失败表明，不能只通过更换int MMA kernel、更多accumulator或提高TOPS来拯救此输入表示。
权重误差此前已有R035/R036模拟证据，本轮不重新归因于权重。FP32隔离不能代表native rounding，
但若这一较理想隔离层仍失败，就没有依据进入双S8完整native实现。

### 访存

本轮写的是诊断与量化开销，不计官方性能，不测量DRAM traffic。预期更少权重的字节收益来自
R035设计，但H13失败意味着其双整数GEMM性能假设不再适用；不根据packed流式读报告推定
grouped native实现能达成带宽或减小延迟。activation的scale traffic、packed weight traffic与
真实kernel L2/DRAM开销均尚未形成正式native证据。

### 通信

单GPU、没有EP/NVLink/集合通信。这里没有任何跨卡通信优化或性能结论。GPU UUID为
`GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，通过launcher在导入CUDA前mask并核验一个
可见实体设备；没有把逻辑device 0当作实体GPU 0。

### 重叠

A8 quant/decode和GEMM在诊断driver中串行，并不试图模拟native流水或claim吞吐。R037流式
读取/反量化带宽不能证明MMA–scale重叠；H13否定activation数值前提后，H14的双整数GEMM
吞吐即使高也无法补偿不能通过的输入表示，按晋级条件跳过。没有频率配对、warmup或cuda-event
性能数字可报告；没有官方benchmark运行时数据被借用为本轮成绩。

## 关闭范围与后续约束

关闭的是：W1 INT8+rb3/W2 INT8-high权重、每token每128-K block对称INT8 activation，以及依赖
高位+residual各一次S8 GEMM的完整native MoE路线。不得继续为该具体activation表示微调scale、
tile、top-k或case，也不通过把隔离模式称作主模式来规避失败。H14未测就不能写541.648 TOPS
通过或失败，也不能引用理论INT8峰值。

这不是对所有低精度表示、weight-only设计或BF16调度优化的否定。新路线必须改变技术假设并
重新预登记：若继续压缩，应优先保留BF16 activation并将缩放/反量化成本移出逐元素路径，或者
提出独立于当前量化误差的表示；若保留BF16权重，则必须直接用基线实测的瓶颈证据改进调度、
权重驻留或主循环。任何性能方向仍需在同一GPU UUID、同协议配对与正式候选全套门禁下验收。

官方reference/check/benchmark及其他项目文件均未修改。没有使用网站或其他模型的优化trace。

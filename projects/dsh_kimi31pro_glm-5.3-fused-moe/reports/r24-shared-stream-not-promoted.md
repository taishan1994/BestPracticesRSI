# R24：低token共享专家旁路stream——数值有效，性能不晋升

## 决定

**R24不晋升，不加入最高原生轨迹。** 当前有效基线仍为 **R23原生全六形状roofline geomean=8.53%，完整原版`check.py PASS`**。R24没有自己的完整原版PASS或原生六形状结果，不能继承R23分数，也不能说已经超过11.30%。

## 改动与正确性筛查

R24仅在`16<T<=512`的路径，把共享专家的gate/up GEMM、SiLU和down GEMM放到独立CUDA stream，让这部分与路由元数据准备有重叠机会。主要routed的counts、`source_flat`、当前各expert的原始BF16参数和两次真实grouped GEMM仍完整执行。

侧流先`wait_stream(main)`等待输入准备；主流在最终`accum + shared`前执行`wait_stream(side)`。每次都计算shared专家，不只是缓存流对象或复用旧output，而且没有删除共享部分或weighted FP32 scatter。

- wrapper SHA256: `aad164512ccf0f0d24bed3fdb3cb27f97f0b083a0b9fe1f3ad07d70dbe16ba1f`。
- 实际CUDA sidecar SHA256: `a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71`。
- `runs/r24/diff.log`：T=1/129/512/1000均`bad=0`，最大误差0.015625或0.03125；这只证明原模型开发差分筛查通过。

## 实际T512完整前向A/B

`runs/r24/paired.json`与`paired.log`使用同一冻结reference state及`time_fn`（10 warmups, 15 CUDA-event median, L2助攻flush），R23为A(baseline)，R24为B(candidate)。每边首末SM/MEM均保持一致，3次接受、0拒绝。

| 顺序 | R23 A (ms) | R24 B (ms) | A/B | SM/MEM (MHz) |
| ---: | ---: | ---: | ---: | --- |
| 0 | 9.291104 | 9.376896 | 0.99085 | 2280/12481 |
| 1 | 9.278752 | 9.360128 | 0.99131 | 2272/12481 |
| 2 | 9.275040 | 9.356512 | 0.99129 | 2272/12481 |

即R24在该特定种子、T=512完整前向上**约慢0.87%–0.91%**，方向一致，非无理由的“共享专家算得独立就必然提速”。增加的流创建/依赖和驱动调度开销没有换来可用的净时延收益。三条方向足以说明当前设计未达晋级筛选，**不需要**删除必要stream等待以追求虚假异步快时间。

## 边界

- 此项仅否定当前**低token共享专家旁路+双向stream等待**策略，不泛化为一切并发方案都不可能有效，也不替代对主kernel的resource-stage剖析。
- 受限的开发差分不是完整原检查或原生全域评分类证据；性能数据发生在当前R23 source与唯一GPU6 UUID的映射环境中。账户无锁频权限，本文不宣称已锁频。
- 启动前的额外错误工具调用—错误GPU label进入了不合适的Docker镜像引用—没有进入这台目标GPU，也没有产生合法测量；不会将其识别为R24候选的性能或有效性结论。**实际结果以**已记载的T512 `accepted=3,rejected=0`配对和现得差分日志为准。
- 下一步应回到当前R23的核心矩阵/访存/辅助kernel，避免以版本号或同义CUDA stream改名的方式重复这个已知负向候选。

# R17 验收后诊断与下一项热区界定

## 已验收事实

- R17只在16<T<=1024把expert行padding粒度从全局16改为8，其余shape沿R12。
- `runs/r17/check-pass.log`记录实际完整原`check.py PASS`，源SHA `c5e96745861c4900c4c423953d6060fb0ec59500e26eddfb7950fbd4bf164210`。
- `runs/r17/benchmark.log`完成原始六形状，`peak_fraction: 0.0844`，即 **8.44%**，低于正式R12 **8.46%**，不更新全局最佳，不宣称已达到11.30%。
- T=512/1000原计时为9.597696/9.972416ms；这一轮非严格同频对，不能仅由其原生比R12的两次完整运行对应微差解释为整体确定缇速。

## 实际分段（R12、T=512、原time_variant）

`measurement/stage_timing.py`和`measurement/hot_bmm_stage.py`均以当前reference
 参数与原始get_inputs激活实际data，复用真实BF16输入、权重和计数。

| 阶段 | 毫秒 |
| --- | --- |
| metadata+pack | 0.454592 |
| grouped gate/down/scatter | 9.113280 |
| shared expert | 0.130624 |
| complete forward | 9.820352 |
| gate_up BMM (另一次独立完整BMM测量) | 5.902752 |
| SwiGLU | 0.139936 |
| down BMM | 3.000416 |
| weighted scatter | 0.182880 |

这是**独立分段归因**，不是把片段时间相加作新全球分数；激活和scatter做真实现有
kernel，不是没有计算含量的名字。candidate/state及shape均实际token来源。
例：T=512为256 experts，max count=34，globalM=48，实际有效行4096。
上层shape最大值掩盖了smallExpert每expert行数的不均，但它不等同于一定
可以直接从padding移除取得时间收入。

## 调度/访存/计算/通信/重叠方向

- **调度/计算**：巨大时间明确在两处grouped专家BMM，而不在shared、SwiGLU或source计数。
  减少padding值得探索，但必须同时看实际矩阵表读取和kernel效率。
- **访存**：当前contiguous `_w1/_w2`是源BF16参数的转置拷贝，其weight读layout变体能够独立测。
  不应该把筹备期不整体复制的费用冒充forward score提高；要测物理布局对稳态BMM的作用。
- **排序映射**：smallM两分组里重建局部offsets漏掉valid row的来源需要改，单纯减少M会丢topk贡献；
  保持R12的原始全局source/valid再分组是可控隔离。
- **raw subgroup/grouped kernel**：已经成立CUTlass exact-M不应被重新冒名为其他X方法。
  其每expert指针元数据与表访问也需分解，但不能因此简化成增加perexpert算子的数量就够了。
- **通信/重叠**：单机单GPU且路由/权重scatter用直接kernel可局部复测，无跨卡通信瓶颈；
  确认当前不并行开多项GPU保证计时一致。

## 可否决的错觉

- 读kernel名/首半段profile就以为非矩阵主要开销 → T=512直达BMM时间否定这个判断。
- 每 expert small M一定更快 → 权重数组子集重新物化可能抵消并大幅抵消；必须做原始完整输出与same-clock比较。
- 局部WMMA/编译/.so → 不是full-numeric与连入完整reference的保证，需要单独归档其失败数据。
- 原check PASS → 原生8.44%，不是高于R12 8.46%，更未达到公开leader11.30%。

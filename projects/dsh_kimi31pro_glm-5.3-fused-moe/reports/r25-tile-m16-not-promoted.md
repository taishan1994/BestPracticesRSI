# R25：threadblock M32→16——四shape筛查正确，T512回退不晋升

## 实际范围

由R23派生，当前CUDA sidecar把threadblock `GemmShape<32,128,32>` 改成 `GemmShape<16,128,32>`，warp维持`16×64×32`，K=32，CUTLASS template的stage参数仍为5，`GroupScheduleMode::kDeviceOnly`未变。[当前源码](../candidates/r25/r25_cutlass_grouped.cu)仍通过连续设备参数上传执行两次真实Grouped GEMM；开发差分不是完整原检。

- wrapper SHA：`6eb8abcbfb65af1431f2e5b8e2c2b3c3703f5007aeed4a100ae7a5eb6728d9c9`（[配对原档](../runs/r25/paired.json)）。
- [diff.log](../runs/r25/diff.log)：T=1/129/512/1000均`bad=0`，最大差0.015625或0.03125；**不能**当成R25自身原check PASS。
- 三组双方首末SM/MEM均为2272/12481MHz，另一次B端SM 2280→2272的拒绝样本保留在原JSON，不删除以美化结果。

## T512完整forward同频配对

| 顺序 | R23 A (ms) | R25 B (ms) | A/B | R25相对慢 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.206112 | 10.275648 | 0.89592 | 11.62% |
| 2 | 9.203776 | 10.281504 | 0.89518 | 11.70% |
| 3 | 9.272096 | 10.400064 | 0.89154 | 12.16% |

数据源为[paired.log](../runs/r25/paired.log)和[paired.json](../runs/r25/paired.json)。三组有效配对中R23中位9.206112ms，而R25中位10.281504ms，基础/候选逐对中位约0.895405；原JSON的summary中位比亦约为0.895405。

## 决定

**不晋升，不插入best trajectory；完整原版原检PASS及原生六形状8.53%仍属于R23。** R25没有自身完整原版六形状score，不能从父版继承成绩。此结果只说明这个确切的threadblock M16替换在当前T512路由与协议下明显慢，不宣称所有M16 tile都必然无效。

# R23：保留CPU总行数校验，消除重复GPU汇总的有效小幅优化

## 实际验收结论

- **当前最佳原生六形状 roofline geomean = 8.53%**，原 `benchmark.py` 输出 `peak_fraction: 0.0853`、`RESULT: OK`。此前有效基准R22为8.52%，本次依据独立同一种类原始评分确认小幅提升，不是把某次局部最快时延拼接为全局成绩。
- **完整原版 `check.py PASS`**：同一wrapper/helper包覆盖全部六shape、三seed和数值压力。检查日志另有 `sidecars=1`、`cuda_language: ok framework=cutlass evidence=global_kernel,cutlass_cpp`。
- wrapper SHA256 为 `ceab2f523103e5c536fd910edfa5911456ee158fa83b6ba9a2437ba5bc2aadd5`；真实CUDA sidecar SHA256 为 `a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71`。
- **任务尚未完成**：公开目标仍须原生全六形状**超过11.30%**。

## 唯一的功能差别

R22已经用一块设备内存连续存放coords、A/B/C/D的**真实GPU地址内容**及leading dimensions。R23保留这整个参数打包结构、当前BF16矩阵、SwiGLU、两次真实grouped GEMM、共享专家和FP32加权散列，只删除`grouped_routed`前导的`packed.size(0) == counts.sum().item<int64_t>()`检查。

之所以可如此筛选，是因为之后仍会从**本轮当前路由**获取active/counts的CPU副本，逐expert构建`row_offsets`，并累计`total_rows`，然后强制执行 `TORCH_CHECK(total_rows == packed.size(0))`。因此**并非删除总row数一致性约束**，只避免在GPU上对同一批counts重复求和和读取总量。后续每expert的原始GPU指针内容、K/N/M坐标、实际访问和FP32scatter都未省略。

`16<T<=512`维持该低T grouped核心；`T<=16`仍是四warp小token weighted-down，T1000和大T继续R12主路径。**没有**结果缓存、按文件名/调用方选择输出、明显降精度、外部模型优化轨迹或修改冻结算子判据。

## 原生六形状实测

| Token | 原生中位毫秒（15 CUDA event trials） | TFLOPS | shape peak_fraction |
| ---: | ---: | ---: | ---: |
| 4096 | 12.654208 | 146.625 | 0.2933 |
| 4127 | 12.631744 | 147.998 | 0.2960 |
| 1 | 0.381984 | 1.186 | 0.0024 |
| 8192 | 18.148512 | 204.471 | 0.4089 |
| 512 | 9.210400 | 25.181 | 0.0504 |
| 1000 | 9.980992 | 45.385 | 0.0908 |

这些来自冻结原 `time_fn`、10次预热、15次CUDA-event测量取中位及计时内128MiB L2刷新，`RESULT: OK`。原始证据为 `runs/r23/benchmark.log`；来源一致的完整原检在 `runs/r23/check-pass.log`。

## 配套开发证据与边界

- `runs/r23/paired.json` 的 R22→R23、T512完整前向A/B均为双方首末SM/MEM相同的三次有效采样，约 **9.209–9.211ms → 9.188–9.195ms**，约 **0.18%–0.23%** 改善。另有一次B端SM从2280变到2272、MEM不变的拒绝样例被保留。该A/B是同一冻结state、piece的测量，不是与非匹配时钟的不同原生benchmark跨进程强行比较。
- `T=1/129/512/1000`的原模型差分全部`bad=0`，最大差为0.015625或0.03125。这仅是开发筛查，**不是**全六形状三seed的原检PASS替代品。
- 没有有效锁频权限，也没有用特权容器按GPU索引调时钟。GPU 6只按指定UUID使用，频率比较均据真实首末NVML读数，未宣称锁频。
- 独立原生run之间可能存在自然DVFS/cache差，故正式强度在完整原版check和此版本原生某次全局score，**不是**仅凭形式逻辑推导的收益。

## 下一优化边界

已失败的WMMA owner寻址、R18权重子集重布置、R17的8.44%与R21的tile负向都不进入原生最高轨迹。下一步应在当前R23源上，针对**真正受测的核心矩阵、访存或外围成本**做独立候选；数学上可独立或看起来调得更轻的封装都不能未经全forward验证就称优。

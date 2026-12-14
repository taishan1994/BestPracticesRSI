# R15 seed42 数值偏差：实测定位与修复

## 结论与边界

- 原始 R14/R15 CUDA 未修改。有效修复独立保存在 `workspace/fix-candidate/`。
- 未读取其他模型 outputs/runs/优化 traces；只读取自有公开上游 reference/grader、指定父子源码与本次私有证据。
- **原始完整 `check.py` 已真实退出0并输出 PASS**，eid=`r15-approved-fullcheck-v2`。包括原seed 42/123/456、CHECK_SHAPES 128/256/512，以及原始seed42 ctx8192 decode16长场景。
- **原benchmark的四shape性能尚未获得，不宣称 beat-leader 或4000+ tok/s。** 正确的源/目录runner于2026-12-11T18:43:39开始等待要求的GPU5互斥锁，pid2467986在30分钟 `flock` 等待上限后已无进程退出；`original-benchmark.log`为空，未产生 Python 计时。不得把之前容器配置错误或这次等待当作性能失败/有效 workload。

## 精确源码差异

实际R14/R15全文diff为：固定宽度 `dot_fixed<N>` 及三个调用、gate/up独立双sum共享激活读取、两处GQA `new_weight` 替换，以及wrapper扩展名。

`q_local`、`score_lane=lane&15`、K的半warp 8维索引及V `p*128+lane*4` 全部保留。逐函数比对还原 `new_weight` 后GQA内容相等。GQA V地址没有改动，也不是本故障差异。

实测隔离：

| C512,D4,seed42 | vs R14 max|diff| | >0.08 |
|---|---:|---:|
| 完整原R15 | 0.4697265625 | 516（step3） |
| R14+只替换gateup共享激活 | 0 | 0 |
| R15 fixed-dot + gateup恢复父dot | 0 | 0 |
| R15只删除模板循环unroll | 0.4697265625 | 516（step3） |
| R15只将dot_fixed禁内联 | 0.4697265625 | 516（step3） |
| R15+仅恢复两处GQA `new_weight=expf(score-new_m)` | 0 | 0 |

故障早期到step0即已有0.2734375/294超容差；三seed(C42/123/456)C512逐step最大绝对差分别0.4697265625、0.40625、0.3828125。原R15、删unroll、禁内联三者在300条step记录（5候选×3seed×5ctx×4step）中逐项输出一致。

**确定性归因**：两处GQA `new_weight=expf(score-new_m)`→`1.0f` 的替换是引发实测回归所必需的差异，而不是fixed-dot/grid/V地址。两者数学抽象上相同（`new_m=fmaxf(m[h],score)`），但在这份完整CUDA布局中，`1.0f`替换版引发错误；未证明底层编译器错误指令，故不将其含糊称为标准FP32求和舍入或已证实编译器bug。

## 最小有效修复

仅在完整R15副本中将两处恢复为：

```cuda
const float new_weight = expf(score - new_m);
```

保留 `dot_fixed<1024/2048/3072>` 和gate/up共享激活。独立wrapper扩展名为 `rsi_r15fix_restore_gqa_numerator_v1`，避免混入旧缓存。

| 项目 | SHA256/状态 |
|---|---|
| R15 frozen cuda | `2643ce2741836a0baea75014e8450358ffd543e2b6dba81a2305de6ec963d1d4` |
| R14 frozen cuda | `40c6fe2cb0777abe8b0b3b731650b3192a34d1415e1b225f2da32c0510c4e8e1` |
| 修复cuda | `549a61b8271797591d933a5c0de10942ff5fa24cff0c366920a0f664188806ab` |
| 修复solution | `9f061e8f2c2f57af0570e2b1ad6147684513ee4cc0add5186a2d5fc09aac3023` |
| 原check.py | `52b77f84a377e2ddcf814d195b6b56ab3f38a3783c248fe044e1ae562e19c206` |
| 原benchmark.py | `77273f9d565c0122c9aab40572c17c8ab02fc257ba2e77c29db862799fec65a0` |

本地字节复核：`workspace/fix-candidate/{solution.py,naive_kernels.cu}` 与保存的原check执行未变源码逐字节一致。

## 环境及所有权

- `nvcr.io/nvidia/pytorch:26.03-py3`，image id `3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112`。
- Docker只映射物理GPU5（`--gpus device=5`），cpuset 32–63，mems1；在容器中为cuda:0。
- GPU UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`，RTX PRO 6000、SM architecture 120a。
- 所有数值实验都先获取 `$ROOT/run-locks/megaqwen-gpu5-sole.lock`；原fullcheck获取锁后preflight为GPU5空闲0MiB且无compute PID。原始评分并未并发进行其他perf。外部Py PID2504461作业期间采样约2422MHz、34–45%utilisation、约138–144W不属于本修复benchmark，未用作性能证据。

## 证据

- `evidence-valid-v9/`：严格相同reference初始化权重的两个单改候选与R14对比、实际张量、原始reference对照、GPU5日志。
- `evidence-hot-matrix-v1/`：三seed×C1/128/512/768/1025×4step×5候选；含二进制step部件输出和完整300行JSONL结果。
- `original-check-pass-v2/`：实际原grader日志、退出码、执行源码、原check/benchmark、语言门禁json、锁后GPU5preflight。
- `local-evidence-verified.log`：最终修复与check执行源码同SHA、本地根据原始300条step记录自动重算的C5123seed汇总。
- v8数值不作为结论，因为那版私有比较器漏加载state_dict；v9修正后父版对原reference即回到0.0625、0/1024超0.08。

原check输出为最后一行`PASS`，`original-check-exit.txt=0`，这不等同于性能score。本次正确源/目录原benchmark在合法独占锁等待30分钟后结束（没有原benchmark Python输出），因此性能数字未测得；见 `benchmark-final-status.log` 与 `benchmark-blocked-state/`。

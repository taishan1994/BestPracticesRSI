# R20 选择门：只在有效形状使用CUTLASS grouped GEMM

本记录仅描述已完成的开发筛选与当前原生验收状态。项目的已确认全局最好仍是R12=8.46%（原检PASS），不是下述局部A/B估计的其它分数。

## 关键选择

`16 < T <= 512` 使用 R11/R19 的真实CUTLASS C++每expert exactly-count grouped GEMM，
以及每 owner/count 的CPU contiguous buffer 数据指针直读。T<=16 保留R12的
four-warp weighted-down，其他形状保留原R12 cuBLAS grouped BMM/fallback。
没有按调用方、输入指针或计时phase改变算子，也没有跳过shared expert/topk。

这是一个**受同频数值验证之后的形状选择**，而不是把所有T<=1024强行改为小M CUTLASS。
旧对账曲线/图不能替代这次完整候选的独立原检或完整原生六形状benchmark。

## R19 的实际同频证据

基线R12、R19新分组+C++ raw CPU scalar decode：
- T512: 3次accepted时延对 `(9.818144,9.512256)`, `(9.808480,9.507936)`, `(9.798976,9.532864)`：约快2.8%-3.2%。
- T1000: 3次accepted对 `(10.141344,10.306784)`, `(10.125344,10.264640)`, `(10.122560,10.286016)`：约慢1.4%-1.6%。
- preserved source_hash、accepted与rejected SM/MEM等完整保存在 `runs/r19/paired.json`。
- `runs/r19/diff.log` T1/129/512/1000 `bad=0`（max 0.015625/0.03125），不能视为完整原检PASS。

因此**没有**将R19整个分支晋级；T1000的负向提示决定R20必须恢复旧best for that shape.

## R20 的实际同频证据

在T512该限制保留源grouped cutlass；T1000按R12原body继续：
- T512 attempt 1/2/3: baseline `(9.644896,9.643168,9.643648)` vs candidate `(9.382880,9.392064,9.382144)`，约快2.67%-2.79%。
- T1000 attempt 0/1/2: baseline `(10.052672,10.037856,10.049184)` vs candidate `(10.047200,10.051104,10.037504)`，整体近中性。
- accepted双方起末SM/MEM完全一致；一条T512不匹配频率样本已preserve，没有宣称锁频。
- 原量测口径10 warmup、15 CUDA-event median、每trial128MiB L2 flush，不是delete metadata或输出计算。

对应源wrapper `ac766dd47f55417010d828a7d2daec6dfaeea39aa02756d125fa40f9a183a63b`，
CUDA sidecar `6a84027b2e1460aa85d47739e929222c990b7af9133487108aa789d58cec303f`。raw package sees only
controlled active/row metadata decoding method and R12 four-warp retention; material/source guards are not inherited official PASS.

## 数值验收的真实状态

- `runs/r20/paired.json` 保存全量pair标量与时钟记录。
- 当前已启动**完整原版 `check.py`**。实际log展现 `candidate_source=...r20/solution.py`、sidecars=1、`cuda_language: ok`、CUTLASS C++支持。
- 继续数值验收通过后，才触发**完整原生六形状benchmark**。
- 在还没读到**R20自身**的完整PASS和fullbenchmark中明确的`peak_fraction`之前，**不得声称已经超过R12=8.46%、总/目标限制11.30%，或任务完成**。

### 下一阶段定位
若该组合完整原分提高，再沿此升级选点继续scope而不是为每一个T写入stale metadata fast-path；
若不能提高、检查失败或T1000并非R12近似中性，就要根据真实日志拒绝/修复，而不是删除失败样本。

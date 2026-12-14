# R28：exact-count 范围扩至 1024；准备路径修正后性能不晋级

## 结论

R28 只把 exact-count grouped 分派及准备唤醒的 **T>512/T<=512 边界同步移到 T>1024/T<=1024**。这样 T1000/T1024 首次 forward 不会先做旧 BMM 转置准备，大 T 首次执行仍会准备实际当前权重。`load_state_dict()` 每次仍将 `_ready=False`；大 T 再次进入才置 True。修正的是内存准备路径，**不是性能提升**。

最终 `../runs/r28/sequence.log` 在相同实际 state 上完成六个连续切换，全部 `bad=0, max=0.03125` 并打印 `SEQUENCE_DIFFERENTIAL_PASS`。T1000 三组接受配对相对 R27 均回退：逐对约慢 **1.1337%、1.0413%、1.1699%**；以逐臂中位计算约慢 **1.0878%**，平均时延方向约慢 **1.1149%**。因此 **R28 为 `not_promoted`，是性能负样，不是仍然受 OOM 限制的不可执行候选；没有自己的完整原检 PASS/六形状 score，不继承 R27 的 8.47% 或 R23 的 8.53%。**

## 实际 wrapper 与 helper 核验

本登记前实际读取了 `../candidates/r28/solution.py`：第114–118行正是

```python
if not self._ready and T > 1024:
    self._prepare()
...
if 16 < T <= 1024:
    return self._low_token(...)
```

第45–48行仍调用 superclass 的 `load_state_dict()` 后令 `_ready=False`；`_prepare()` 第50–55行仍生成当前 routed/shared 的转置副本并置 True。T<=16 small path、16<T<=1024 exact grouped path、T>1024 BMM path 共存。不是仅修改 docstring 或依据字段名推导输出。

- 本地与远端一致 wrapper SHA：`be0a9fbc433a5349f4e0e1b673a95e901e6d6623035794f46050e1bb202c6e76`。
- `../candidates/r28/r28_cutlass_grouped.cu` SHA：`1f781689c6873ec4f7dd1d8d941b5c4ac6b3674c766140b22133e716051f1e29`，与 R27 helper 相同：TB 32×256×32、warp 16×128×32、5 stages、`kDeviceOnly` 不变。
- 本地用以下只读脚本核对 wrapper 条件时，变换 r27→r28 名称后的 body 比较为 False，**原因正是两处真实阈值变化，不能只当作 release 名替换**：

```python
x = Path("candidates/r27/solution.py").read_bytes()
y = Path("candidates/r28/solution.py").read_bytes()
body_equal_after_names = (
    x.split(b"from pathlib import Path", 1)[1].replace(b"r27", b"r28")
    == y.split(b"from pathlib import Path", 1)[1]
)
# False；第114与117的512→1024属于真实功能差异。
```

原始 BF16 矩阵、当前 row offsets、exact per-expert counts、两次 GEMM/SwiGLU/shared/weighted FP32 scatter 全在 helper/wrapper 保留；无 output cache、owner pruning 或错误准备状态的替代品。

## 顺序状态回归：原样 literal 输出

`../tools/verify_r28_sequence.py` 存在且已读取。它用原 reference、实际 `reference_dev_9981.pt` 加载权重，先 T1000/T1024 再 T4096，再回 low-T，并再次 `model.load_state_dict(state)` 复测。`../runs/r28/sequence.log` 先记录 `WRAPPER_SHA256 be0a9fbc433a5349f4e0e1b673a95e901e6d6623035794f46050e1bb202c6e76`，随后原文为：

```text
{'step': 'first_exact_count_T1000_without_BMM_prepare', 'tokens': 1000, 'bad': 0, 'max': 0.03125, 'prepare_ready': False}
{'step': 'exact_count_T1024', 'tokens': 1024, 'bad': 0, 'max': 0.03125, 'prepare_ready': False}
{'step': 'big_T_does_prepare_real_weights', 'tokens': 4096, 'bad': 0, 'max': 0.03125, 'prepare_ready': True}
{'step': 'return_to_exact_count_after_big_T', 'tokens': 1000, 'bad': 0, 'max': 0.03125, 'prepare_ready': True}
{'step': 'after_load_state_dict_exact_count', 'tokens': 1000, 'bad': 0, 'max': 0.03125, 'prepare_ready': False}
{'step': 'after_load_state_dict_big_T_prepare', 'tokens': 4096, 'bad': 0, 'max': 0.03125, 'prepare_ready': True}
SEQUENCE_DIFFERENTIAL_PASS
```

这验证了上述序列的状态准备顺序，**未出现 state mixing 导致的通过**：后续 exact path 可复用大T已准备的权重，重新 load state 后又强制重备，而不是把旧副本视作当前权重。该序列差分不代替完整 checker。

先前 `../runs/r28/diff.log` 是**旧阈值错误路径**的历史证据：T=1/129/512 bad=0 后，T1000 执行原第115行 `_prepare()`，申请 8.00 GiB 时 OOM。最终 sequence 表明修正已越过该准备问题，因而后续不晋级理由是**实际配对性能回退**，不是把 OOM 继续当 R28 的最终状态。

## T1000 原始配对（R27 A / R28 B）

`../runs/r28/paired-t1000.json` 与刚取回的 `paired-t1000.log` 一致，见相同 wrapper SHA、state SHA=`20ce20fe56de9b308d12b647e5bc3108ef34061b88981a2632aa12e6cc83c9a2`；time_fn 保留 10 warmup、15 CUDA-event median、L2 flush。每臂首末 NVML SM/MEM 均一致方为 accepted：

| attempt | A=R27 (ms) | B=R28 (ms) | B 相对 A 变慢 | 双方 SM/MEM (MHz) |
| ---: | ---: | ---: | ---: | --- |
| 1 | 10.124928474426270 | 10.239711761474610 | 1.133670% | 2272/12481 |
| 2 | 10.138463973999023 | 10.244031906127930 | 1.041262% | 2272/12481 |
| 3 | 10.133791923522950 | 10.252351760864258 | 1.169945% | 2272/12481 |

中位数为 A=10.133791923522950、B=10.244031906127930 ms，`A/B=0.9892386138958592`。算术均值 A=10.1323947906494、B=10.2453651428223 ms，均值变慢 1.114942%；均值不是全局 geomean，也不是取得全局成绩。

原始 JSON 另保留 rejected `attempt=0`：A=10.160544395446777 ms，A before=[2280,12481]、after=[2272,12481]；B=10.257535934448242 ms、首末都 [2272,12481]。它因 A 时钟变化不参与 accepted 结论，并未删除或倒填到有效三组。不能把这些自然采样称为锁频，也无全 shape 同协议配对。

## row 容量假设的证伪边界

`../tools/analyze_route_padding.py` 对 T1000 的既有统计给出：真实 route rows=T×K=8000，旧 BMM 容量 16384，容量/真实 rows=2.048；`ceil(M_i/32)` 累计 rows=11840，/真实 rows=1.48。这些是先前工作的载荷比例资料，本登记只读取现有统计脚本、未重新执行 GPU 统计；它们也不是 FLOPs、DRAM 流量或时延比例的证明。即使 grouped 能减少 M padding，完整 forward 配对仍为负，故不把这个假设升格为性能结论。

## 记录范围

本轮只归档原始证据、报告及 iteration record，不运行完整 R28 check 或六形状评分，不改动 verifier/timing/hardware。R23 当前最佳 8.53% 不变，R27 有效低分 8.47% 保持独立，R28 不进入 best-point 轨迹。

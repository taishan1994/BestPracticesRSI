# R27：thread block N=256、warp N=128 的独立筛查结果

## 结论

**真实 CUDA 编译与四形状差分通过；T512 完整 forward 三组同频配对均小幅正向，但未达到“大幅明确正提升”，因此不宣称晋级或越过原生全场 11.30%。** 本任务未运行 R27 的独立原版 `check.py/benchmark.py`，它没有自己的原生全场分数。已有合法 R23 的完整 `check.py PASS` 与原六形状 **8.53%** 仍单独作为基线证据，不能借给 R27。

本候选独立目录为 `candidates/r27/`；真实远端目录为 `/home/redacted1/kb-glm52/work/r27`，远端证据为 `/home/redacted1/kb-glm52/runs/r27`。下列数值和 SHA 没有借用其它候选的实验输出。

## 实现与差异核验

CUTLASS：
```diff
- using TB = cutlass::gemm::GemmShape<32, 128, 32>;
- using Warp = cutlass::gemm::GemmShape<16, 64, 32>;
+ using TB = cutlass::gemm::GemmShape<32, 256, 32>;
+ using Warp = cutlass::gemm::GemmShape<16, 128, 32>;
```

实际 CUDA helper 除了这两处没有其它源改动：将两处 N 数值逆替换可逐字节恢复到题述 R23 helper SHA `a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71`。

wrapper 除真实模块 docstring 外只改变 source、build directory、extension name 及错误提示中的 r23/r27 数字，不使用 wrapper 实现新算法，未修改 Python dispatch、原问题、计时器或容差。独立 `runs/r27/source_identity.py` 与 `verify_wrapper.py` 对字节主体作同一验证，分别得到 `wrapper_all_release_names_only_after_docstring=True`、`byte_exact_body_after_r23_names=True`；代码语法检查也通过。初次 wrapper 起草的 CRLF/LF 不一致被规范化后，最终 SHA 对应的 diff 和配对已原样重跑，所以交付只使用最终文件测量，不混用旧 SHA 数值。

最终文件 SHA256：
- wrapper `candidates/r27/solution.py`：`14d9c5cbfdc6693858da1ebd2c12981904b03e7239e2205b54da53faa22e508b`。
- helper `candidates/r27/r27_cutlass_grouped.cu`：`1f781689c6873ec4f7dd1d8d941b5c4ac6b3674c766140b22133e716051f1e29`。
- R23 wrapper 仍 `ceab2f523103e5c536fd910edfa5911456ee158fa83b6ba9a2437ba5bc2aadd5`，helper 仍 `a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71`；本次未改 R23 源码。
- 真实扩展 `work/r27/.build_r27/glm52_moe_r27_grouped.so`：`9935510f54c17ad48655110893490d41e9b7b3e01d8c9ad662bb68378f190baf`。

wrapper 指向 `_source = _HERE / "r27_cutlass_grouped.cu"`、`.build_r27`，扩展 `glm52_moe_r27_grouped`。MMA 仍为 `GemmShape<16,8,16>`、K32、5 stages、`GroupMode::kDeviceOnly`，C++ 中 FP32 accumulator 与 epilogue 类型、原始 BF16 权重/两遍 GEMM、SwiGLU 和 weighted FP32 scatter 全保留。CPU 每 expert 累计 `total_rows` 和 `TORCH_CHECK(total_rows == packed.size(0))` 未删除。没有 glance/skip、共享专家旁路、数学替换、缓存输出或 select phase，也没有改动设备参数字符程和指针 lifetime。

## 实际编译与 CUTLASS 存储限制检查

已读取当前容器库中的 `default_gemm_grouped.h`、`kernel_gemm_grouped.h`、`mma_multistage.h`。此实例走 `MmaMultistage`，内部 LOAD/MMA 仍为 BF16 与 FP32 accumulation。grouped `SharedStorage::kernel` 为 mainloop/epilogue 的 **union**，但独立 `problem_visitor` shared storage **不能** overlap。因而不能用一个简单共享内存猜测或者只编就称资源成本好；编译后四形状 real execution 与 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 是成功实测。

使用 `nvcr.io/nvidia/pytorch:26.03-py3`（CUDA 13.2）完成初次全实例编译/extension import，返回 exit 0。`runs/r27/build.ninja.log` 记录实际 `r27_cutlass_grouped.cuda.o` 编译及 `.so` 链接。最终 wrapper 在 remote 实际导入与新测试中执行。设备 probe 为黑字 `extension glm52_moe_r27_grouped` 和 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`。

仅用 `--gpus 'device=6'`（GPU6 指定 UUID）运行容器，没有 `--privileged`、控频或其它 GPU 操作。`nvidia-smi`/`docker ps` 读取仅做核对；进程之间的其它容器不干预。

## 原始引用差分

原 `/kb/work/cached_diff.py`、`/kb/work/reference_dev_9981.pt`，seed 42、未改容差，四个指定 token size：

| T | bad | max 绝对差 |
| ---: | ---: | ---: |
| 1 | 0 | 0.015625 |
| 129 | 0 | 0.03125 |
| 512 | 0 | 0.03125 |
| 1000 | 0 | 0.03125 |

`runs/r27/diff.log` 含 `DEVELOPMENT DIFFERENTIAL PASS`。这是开发差分，不伪装成完整原版 checker 或原生 score。

## 配对全长 T512（最终 wrapper `14d9c5…`）

使用未改的原 `/kb/work/paired_clock_bench.py`，同一 GPU、同一 frozen reference state（`20ce20fe56de9b308d12b647e5bc3108ef34061b88981a2632aa12e6cc83c9a2`），-tokens=512, --repeats=3,--max-attempts=20。`time_fn` 冻结为 **10 warmups、每次 15 CUDA event 采样的中位数、L2 flush**。每次 attempt 顺序为 R23 A / R27 B 交替，只有每端 first/last 的非零 SM/MEM 相等可接受，拒绝样本保留。

**3 accepted，0 rejected：**

| attempt | R23 A (ms) | R27 B (ms) | A/B | 首末 SM/MEM (MHz) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 9.254208 | 9.242880 | 1.00123 | 2272 / 12481，双方一致 |
| 1 | 9.252160 | 9.234880 | 1.00187 | 2272 / 12481，双方一致 |
| 2 | 9.241568 | 9.221760 | 1.00215 | 2272 / 12481，双方一致 |

有效样本中位 **A=9.252160 ms，B=9.234880 ms**，绝对中位减少 **0.017280 ms**，约快 **0.1868%**。这只是 T512 开发全 forward 的小幅中位改善，不代表超过 R23 完整中位约 9.21 ms 的足够大幅重复提升，也不表明原六形状 score 达成或超过 11.30%。

原始逐 pair 精确值、首末时钟和 baseline SHA/state 均保存在 `runs/r27/paired.json`（SHA `b98aaaa3e66719a604e90c59e98fc0678c63ec7576fb348ad3d1ef658ce37a80`），`candidate_sha256=14d9c5cbfdc6693858da1ebd2c12981904b03e7239e2205b54da53faa22e508b`；原始 stdout 为 `runs/r27/paired.log`。不宣称锁住频率，也没有挑选、删除拒绝样本或更换时间函数。之前捕获日志时曾遇到文件竞争，最后一次完整原样取证另得到上述 3 accepted/0 rejected 数据；最终报告及发布文件只采用这组最后完成的原始 JSON 与 stdout。

## 可采证据文件与停止理由

- `candidates/r27/solution.py`、真实 CUTLASS `candidates/r27/r27_cutlass_grouped.cu`。
- `runs/r27/diff.log`、`paired.log`、`paired.json`、`build.ninja.log`。
- `runs/r27/extension-device.log`、`source-identity.log`、`source_identity.py`、`verify_wrapper.py`、`verify_evidence.py`。
- 仅读取的现有协议/源分析参考副本：`cached_diff.py`、`paired_clock_bench.py`、上述 CUTLASS headers；原始协议未编辑。
- 此报告也已放远端 `runs/r27/report.md`。

到这里停止是因为指定 N tile **能编译、全集筛查 bad=0、配对一致方向但性能收益仅约 0.187%**。按本阶段的门槛不继续耗费完整原检/评分，既不虚构 PASS 或 8.53 以上分数，也不编造资源上限。早期工具引号/日志文件竞争错误均已用真正脚本和真实输出处理；它们不是 CUDA kernel 失败。所有由我启动的 background job 已收集完成，不遗留未交代的 R27 后台任务。

---

## 后续正式结果附录（2026-12-13 证据同步，不改写上述历史筛查）

上文“没有自己的原生全场分数”是此前独立筛查结束时的历史状态，**现在已经被后续已完成的同一 SHA 原检和评分结果取代**，不再作为当前状态引用。本附录只补充后续事实，保留上文当时的工具结论和全部原始配对数字。

- 后续 `runs/r27/check-pass.log` 记录同一 wrapper SHA=`14d9c5cbfdc6693858da1ebd2c12981904b03e7239e2205b54da53faa22e508b`、完整原版 **`PASS`**；`check-driver.log` 记录 `finished=r27/check rc=0`。
- 后续 `runs/r27/benchmark.log` 也是该 wrapper SHA，六形状依次 T4096=12.846912 ms/.2889、T4127=12.650208 ms/.2956、T1=.381856 ms/.0024、T8192=18.609407 ms/.3988、T512=9.241952 ms/.0502、T1000=9.961824 ms/.0909，最终为 **`peak_fraction: 0.0847` / `RESULT: OK`**。
- 因而 R27 现在有合法的原生 score 与完整原检 PASS，正式保留为 **8.47% 的有效低分快照；它仍低于当前 R23=8.53%，不属于 promotion，不追加 best-point。** R23 仍高，公开目标超过11.30%也尚未实现。
- T512约0.1868%开发配对方向仍仅作参考资料，不改写早先筛查 raw 数值，更不能作为 R27 的全局 gain。独立六形状 score 不是所有 shape 都同频的严格配对，保留自然DVFS/cache/system state差异，无锁频声明。新结果详见 `reports/R27-valid-result.md`。

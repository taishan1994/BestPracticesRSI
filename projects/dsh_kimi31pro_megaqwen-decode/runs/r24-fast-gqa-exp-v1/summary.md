# R24 rc0 GQA FM expf → __expf：实际结果

## 结论

新候选已编译，并完成原始完整 check 与原始四 shape 五 trial benchmark。原检查输出 `PASS`，真实容器最终 RC=0。四个原始展示 `tok_s=[4603.780,2367.347,1715.158,559.866]`，`direct_geo=1798.6272854640467`，原 `peak_fraction=0.0360`；`direct_geo/50000=0.035972545709280934`，用于清晰区分 rounded official output。**没有超过 4000 tok/s。** 相对于用户给定 r21 `geo=1784.41187386165`，单轮比率是 1.007966440826037（约+0.796644%），但不是三次配对稳定性结论。

## 单点改动母源与证明

仅完整 copy r21 两个文件，保留父源 SHA `solution=5a86cae16b09effbf4918ce4b30bbd58985bb221331052f7420a72561676938a`、`cuda=139878d8401f7c5f4cab413051e2a1097f359147dcd515dfa967b0704a2439b4`。改动仅有 module name，以及两函数 `gqa_shared_attention` / `gqa_pair_complete` 共四处 `expf → __expf`。新 SHA 是 solution `ae3e542440e98aca6f71e424c607ad8f92bbf784d70d7903477e00a2d7bdf35f`，CUDA `40b5bcaa023f66e18e7900735886d6d5390ac2b79f0caee8e16c598d9f122372`。

未使用其他模型 trace/output，未全局替换，未动 `gqa_shared_merge`、局部 partition/warp `expf`、global max 或 GateUp sigmoid。FP32 FM m/l/weighted、所有 K/V 点读入和权重贡献、halfwarp Q0/Q1 状态、splits、scheduler、cache/noise/BF16、其他 dense 和 timed 入口 H2D 全保留。old/new exponent 仍分别基于 original max-preserve 的 `m[h]-new_m` 和 `score-new_m`。此改动允许小浮差，但实测 `max_abs`、`max_rel` 原始 checker 未逐项输出，故不编造。

## 实际四档

每项均来自原 `benchmark.py` 的四档五 trial fresh real prefill 取中位 wall；native H2D 在 timed decode 完整保留。下表的 `implied_wall_s` 由 `decode_steps / printed_tok_s` 生成，不是替换原四个小数位的 wall 重算分数。

| Context | D | tok_s（原始打印） | decode_wall_s（原始） | peak_fraction（原始） | implied_wall（派生） | r21 tok_s | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 64 | 4603.780 | 0.0139 | 0.0921 | 0.01390162 | 4592.208 | 1.0025199 |
| 8192 | 64 | 2367.347 | 0.0270 | 0.0473 | 0.02703448 | 2340.852 | 1.0113185 |
| 32768 | 32 | 1715.158 | 0.0187 | 0.0343 | 0.01865717 | 1699.505 | 1.0092103 |
| 131072 | 16 | 559.866 | 0.0286 | 0.0112 | 0.02857827 | 554.961 | 1.0088385 |

Geo 严格由四个原始打印值 `4603.780*2367.347*1715.158*559.866` 的四次根得到；不用平均 fractions。有读数的单档 improvement 与亲源比值只是在这轮实验 host-lock 上的观察，不代表严格同频配对和重复稳定提升。

## 物理 GPU / run / compile proof

- GPU5 UUID：`GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`；NGC 26.03-py3 image digest `3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112`；未换环境。
- 工作区 `$R/runs/r24-fast-gqa-exp-v1`；主 proof 是 rc0。容器 `mqa-r24-gqa-exp-v1`，CID `e9aedc50c80548b9845823d3c3939b0b62b4d90c8fcf217e23be7551118e43`。
- 首次 rc0 `pid449495` 只发生 evaluator 子目录 mkdir 失败（未创建容器，未编译或未 GPU work）。重跑 `pid450372` 是实际成功 process，src/module 同一 SHA；最终 `FIN_RC=0`。它等待 while earlier worker 420654 was running，并且直到 get lock 和 zero-target occupancy 才开始。residual running docker jobs 不存在，容器 exited 留证。
- runtime 为 `uid=569004649 gid=569004649`，`USER=LOGNAME=runtime`，getpass runtime，源码 sidecar 位于同候选 readable 副本，check 在候选工作副本写 `cuda_language.json`，公共文件不改。
- `.so` 已经取回本机，本机 SHA 与远端输出一致：`813be5f4560576141d527431e60a14a85670a5f464d418f3cdbc222621380487`。不是仅将本地 source SHA 写作 compiled hash。
- 完整 docker log SHA `1ad99102ac55ab6c72577fdeae6609ec9d87662236d73ce900b5c5d51fd94919`。

## 实测频率/功耗/owner

真实命令 `nvidia-smi -i5 --query-gpu=uuid,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv,noheader -lms 1000` 记录，原始 CSV 没有额外伪造时间常量。

- 1000ms 真正 stream 1122 行，target UUID 全匹配；monitor stderr 为空。
- SM 180–2430 MHz，MEM 恒定 12481MHz，power 58.18–391.75W，util 0–100%，memory 峰值 7055MiB。
- 这个 stream 覆盖编译/prefill/计时/清理，因此不能称为只含 decode 的稳定锁频统计。原始wall保持四位小数；另步数/printed_tok_s 提供impliedwall以复核geo，不代替原始计时显示。
- 首次持锁 snapshot: other GPU compute-owned PIDs 保留，GPU5 无计算 PID、0 MiB；previous 420654 已结束才运行。收尾发现 GPU5 无计算任务且 memory0；下面 other GPU 的 running PIDs 不影响目标卡报告。
- 实际容器已 ended exit0，GPU hostlock 释放。未 kill 任何 other job。

更详细的完整文件说明见 evidence-map.md。只有本轮与父班的 in-run 算术对比，故不发布排名或 stable optimize claim，下轮若要保留，应重跑既有父源、A/B/abba 同条件做稳定本地化验证。

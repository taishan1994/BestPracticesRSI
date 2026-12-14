# R9 独立原检与测频 after：源绑定完成

## 实际执行身份

- 远端：`/home/redacted1/rsi-megaqwen-kimi/runs/r9-verified-lock-actual-1`；原始问题只有你指定的 MegaQwen Decode fixture。
- 物理 GPU5（非逻辑编号）：`NVIDIA RTX PRO 6000 Blackwell Server Edition`，UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`。
- host lock：`/home/redacted1/rsi-megaqwen-kimi/run-locks/megaqwen-gpu5-sole.lock`；真实 checker caller log `.../driver/mqa-r9-actual-check.log` 明确 `SHARED_LOCK_ACQUIRED`。benchmark runner 同一锁再次获取，待任何存在 checker caller 退出，不向旧 workload 发停止信号。
- 独立编译 cache：`$TORCH_EXTENSIONS_DIR=/cache/torch`，不是借用别的运行二进制。check `[2/3] nvcc ... -arch=sm_120a` 与 `[3/3]` link 成功后，本 run `.so` 留在 isolated cache。

## 初次基础设施错误与最小修复

- `.../runs/r9-verified-lock/check.log`：首批运行只能证明取到了共享锁并做 SHA256 快照，容器 `/mnt/work/benchmarks/problems...` 缺少 `cuda`，在 `run-check.sh: cd` 失败。无 compile、无数值 PASS；本目录不改写，保留可审计历史。
- 运行器 `sed -i 's#library_command_guard/##'` 与正确挂载不符，新 `mqa-r9-actual-check-fixed.sh` 仅改 `cd /mnt/work/benchmarks/cuda/problems...` 与固定同名容器判断；官方 reference/check/benchmark/YAML/shapes 均不改。
- 该脚本本身保存了 `CHECK_RC 0` 而不是仅看 `PASS` 文字。`flock` 继续由原 gate 提供同一根 host lock 和 legacy 序列等待。

## Correctness 最终证据

- CID `39d25c80f20ccb48044549d07f11cd708438e7e7be651f6e4d047d9ce7060f4e`；caller host PID 2115521，启动 13:15:17 UTC，caller 13:18:09 UTC 已退出。
- 实际命令：容器路径 `/mnt/work/benchmarks/cuda/problems-rtxpro6000/03_megaqwen_decode` 中 `python -u check.py`。原始 3 seeds×3 CHECK_SHAPES及C8192/D16全gate。
- `check.log` 第29行正确UUID，30–35行候选与校验脚本哈希；第36行 `cuda_language: ok framework=cuda_raw evidence=global_kernel,cuda_header`；37–60行真实编译/链接；第61行独立末行 `PASS`。caller 此后 `CHECK_RC\t0`。
- check 结束GPU5可用性非阻塞lock probe 0，UUID不再在compute owner列表，随后才允许测频。

## 原四 shape 测频和时钟

- Benchmark CID `79eb0b00f0a18254c95e834f754742cb869cca6521d6f2fe41b39d9c86508fd8`，caller host PID 2122983，启动13:18:23 UTC，complete marker 13:35:40 UTC；退出 `BENCH_RC 0`，容器已清理。
- 原始 `python -u benchmark.py`；`problem.yaml num_perf_trials=5`，所以原始 median5，四 shapes 每档有完整预填充、warmup再预填充与5 trials，不能由首行称为全表格。
- `benchmark.log`：2k=`4236.250 tok/s` / 0.0151s / prefill0.7562s；8k=`2216.191 tok/s` / 0.0289s / prefill2.7576s；32k=`1649.622 tok/s` / 0.0194s / prefill15.2286s；128k=`543.293 tok/s` / 0.0295s / prefill126.2899s。`RESULT: OK`，原 `peak_fraction: 0.0341`。
- 由四个未由旧结果借用之 tok/s 行解析计算geo平均 `1703.1458063503035`，full-precision fraction=0.034062916127006064。
- `clock-power.log` 是目标GPU每1秒的CSV（timestamp,uuid,SM,MEM,power,utilization,memory）：1016条样本覆盖13:18:23–13:35:40 UTC。全起止窗中位SM2422MHz、MEM12481MHz；最大SM2430MHz、功耗409.89W。首末包含idle样本，不把窗口中位说成各decode事件同频同步采样。
- 前/后run passport三叉：local/remote R9与快照相同，P/solution hash163c0174ccbc8911b8a448658e641fc5ad06cf49945b2dad69123cb81872a5d8，cu hash a64f861015f2c171fc681908d7b47605e01564e511a9e8ea0ed0cecdf3bd0598。原始 check/reference/shapes/YAML/benchmark hash亦在实测前打印，跑后不变。

## 隔离、约束与下一 checkpoint

- 13:35:53 UTC，GPU5实测0MiB，目标UUID不在compute owner列表；除其它物理卡的独立任务外没有占用GPU5的项目 job。`nvidia-smi` 不再出现本 runner 的 GPU5 python PID。时钟monitor也用其自己的PID经trap INT收口，无kill建议或别的workload强制停止。
- R8旧caller在启动前已经完成，完整benchmark.log仅用来确认旧工作自然结束；它不作为R9数值/trace/性能证据。没有复制别的模型材料。
- 本轮 check 和 benchmark 顺序独立持锁，相同源+cache快照，不等同 `check.py && benchmark.py` 同一shell。`remote-canonical-run.sh` 是未来可恢复的单容器单shell命令，未执行，不作为当前运行廉价代替。
- 没有R2/R9同频配对，没有publish annotation，没有declared rank。本轮source-level audit局限为候选与5个原fixture的逐文件身份、运行日志与实时GPU owners；未声称完成整仓污染审计或全官方结果可发布审计。
- 因此无需legacy waiting或新的task。需要正式比较时，下一checkpoint由相同官方fixture和clock/pairing约束承担。

# R24 rc0 evidence map — completed observed run

下表的基础远端 root 均为 `$R/runs/r24-fast-gqa-exp-v1/rc0`（`$R=/home/redacted1/rsi-megaqwen-kimi`）；evidence 文件已经通过项目 `tools/get_evidence.py` 下载到本表所在 `runs/r24-fast-gqa-exp-v1/fetched/`。

| 内容 | 证据文件 | 实际状态 |
| --- | --- | --- |
| 启动时钟、UID、目标 UUID、sidecar/public hash、image | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__start-device-hash.log` | 完整实际记录，public 五 hash 前缀均匹配 |
| 容器内复制后的 hash | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__docker-logs-full.log` | solution/cuda 字节与本地 candidate 一致 |
| Lock wait/acquire | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__lock-events.log` | rc0 retry PID450372、acquire 15:53:43Z |
| Owner before 完整 snapshot | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__owners-before-clean-snapshot.log` | 其他 GPU compute PID 保留；目标 GPU5 none、memory0 |
| 精确 ended CID/image/UID/exit | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__container-inspect.log` | e9aedc50…1118e43、exited0、16:13:07.721871842Z |
| 完整 `docker logs` | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__docker-logs-full.log` | 80 行，含 PASS/4 shapes/RESULT/完成 marker；local SHA `1ad99102…9419` |
| 直接绕过 `docker logs` 收集的 stdout/stderr | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__check-attempt.log` | 与完整 docker logs 本地下载字节逐字一致 |
| True container final RC | `fetched/runs__r24-fast-gqa-exp-v1__rc0__FIN_RC.txt`、`…__fin-rc-only.txt` | `FIN_RC=0 ...16:13:07+00:00` |
| 原 language gate 的独立 task 副本 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__task__benchmarks__cuda__problems-rtxpro6000__03_megaqwen_decode__cuda_language.json` | `framework=cuda_raw ok=true` |
| 原始四 shape 结果 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__benchmark-summary.log` | 四档 tok_s/wall/steps，peak_fraction 0.0360、RESULT:OK |
| Direct 四 tok_s 乘积四次根 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__direct-geomean.json` | `geo=1798.6272854640467`，`escaped=false` |
| Local recomputation 与 SHA 验证 | `rc0-derived-metrics.json`；`summarize_rc0.py` | parent ratio 1.007966 等派生字段，不冒充独立计时 |
| 1000 ms 原始时钟功率 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__clock-power.csv` | 1122 个实际 GPU5 行 |
| 遥测 PID/命令时间说明 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__monitor.log` | PID451996、1000ms；不包括人工时间戳 |
| 遥测 stderr | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__clock-power.err` | 0 bytes |
| 输出 .so / 下载本机哈希 | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__compiled-extension.so` | remote/local SHA `813be5f4560576141d527431e60a14a85670a5f464d418f3cdbc222621380487` |
| owner after / last state | `fetched/runs__r24-fast-gqa-exp-v1__rc0__evidence__compiled-and-owner-after.log`、`…__final-state.log` | 只列真实 other GPUs；GPU5 0 MiB、idle |
| 初次 mkdir-only failed driver | `fetched/driver__r24-fast-gqa-exp-v1-rc0.log` | 未创建容器；未运行 GPU；保留于 rc0 源记录，不等于 CUDA failure |
| 实际成功重跑 driver | `fetched/driver__r24-fast-gqa-exp-v1-rc0-rerun.log` | 完整四行、direct geo 输出 |

已取证差异说明：运行早期即时 CID 查询因在并发启动窗口而写入空 CID，但随后的只读检查给出同一指定容器 `e9aedc50…1118e43`，之后的实际 `docker inspect`、`docker logs` 和最终 RC 也均对应这唯一容器。没有把 running 时 `exit_code=0` 的 Go 结构体默认值称为完成 RC，最终结果以容器结束后的 inspect 为准。

本轮完整运行已终结；docker 容器保留为 exited 证据、不是 dangling running job。所有路径与成功状态可重放核验；不读取或附带其他模型结果。

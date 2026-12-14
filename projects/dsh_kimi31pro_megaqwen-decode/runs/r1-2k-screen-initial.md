# R1 内部2k筛选（非正式、并发状态）

- R1 当前完整原始 `check.py`: PASS（seed42/123456包含8k长点），候选可用于性能测量。
- 真实 decode five trial wall: 0.0530032059、0.0529279211、0.0508127548、0.0508854399、0.0508925938秒（前after compile, erasednone）。
- sorted wall: `[0.05081275478005409,0.05088543985038996,0.050892593804746866,0.05292792106047273,0.05300320591777563]`。
- 中位墙钟0.050892593804746866 => 1257.536896294 k approx.
- 当前另一原128k基准还在运行，因此该批筛选不独立、不与其它run直接排名。只能显示新实现短ctx当前不优于R0原始1407.44 measurement average baseline。
- JSON输出错误 `_CUuuid` 是报告器序列化缺省，愿意通过str(properties.uuid)修复; 不改score或source operator状态。
- Next: GPU5独占后 R0/R1 alternating same protocol SM/MEM/power window AND complete official4 shapes；不叫test胜利。

No other-model traces/solutions or public leaderboard archives were read or used.

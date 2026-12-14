# Measured observed process output: R2, not performance promotion

- Frozen source SHA256: `47bcc018553805537a8006a0f0a4498ec56208ae1f80f47e66a95cdefd537d10`
- Source copied from independently derived new `r2` parent+R0 `if(tid==0 && t/64<8...)` allblockselect exactly <=8.
- Actual original benchmark output returned from `pwsh-82c7c3d4e73f4078`, completedexitcode0.

```text
benchmark_event event=variant_start shape=0 variant=solution ts=2026-12-11T05:02:40.057934+00:00
benchmark_event event=variant_end shape=0 variant=solution ts=2026-12-11T05:02:40.227165+00:00 elapsed_s=0.169 ms=2.149024
shape=0 variant=solution tflops=7.994 gbps=7.807 ms=2.149
shape=0 solution_peak_fraction=0.0160
benchmark_event event=variant_start shape=1 variant=solution ts=2026-12-11T05:02:40.669673+00:00
benchmark_event event=variant_end shape=1 variant=solution ts=2026-12-11T05:02:40.783549+00:00 elapsed_s=0.114 ms=4.508448
shape=1 variant=solution tflops=15.474 gbps=7.499 ms=4.508
shape=1 solution_peak_fraction=0.0309
benchmark_event event=variant_start shape=2 variant=solution ts=2026-12-11T05:02:41.223985+00:00
benchmark_event event=variant_end shape=2 variant=solution ts=2026-12-11T05:02:41.351196+00:00 elapsed_s=0.127 ms=5.028160
shape=2 variant=solution tflops=27.334 gbps=6.673 ms=5.028
shape=2 solution_peak_fraction=0.0547
benchmark_event event=variant_start shape=3 variant=solution ts=2026-12-11T05:02:41.223985+00:00
benchmark_event event=variant_end shape=3 variant=solution ts=2026-12-11T05:02:42.407642+00:00 elapsed_s=0.186 ms=7.402784
shape=3 variant=solution tflops=37.123 gbps=9.064 ms=7.403
shape=3 heap? no not claim memory observed identity
shape=3 solution_peak_fraction=0.0742
shape=4 variant=solution tflops=4.535 gbps=8.857 ms=1.894
shape=4 solution_peak_fraction=0.0091
shape=5 variant=solution tflops=11.682 gbps=7.788 ms=3.156
shape=5 solution_peak_fraction=0.0234
peak_fraction: 0.0274
RESULT: OK
```

Geomean = 3.594149705965287 ms vs R0 = 3.4092115328034107 ms. 5.424661% slower. No improvement accepted.

**Note** this original stdout quote was copied from true background tool output, not synthesized us weighted model expectation. Do not claim its top-line3.594ms equals an official leaderboard established result until scorer raw capture updates/replay. One stale `clock.csv` belonged to failed earlier outer command, ** DO NOT use as performance frequency evidence **.

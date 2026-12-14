# R29 measured outcome

## Correctness and source
Original smoke compiled and passed without tolerance changes. `(S,D)` `(1,64),(65,64),(127,64),(129,128),(513,64)` report `bad=0`; max absolute errors are `0,3.814697265625e-06,0,0.000244140625,0.000244140625`. Each key continues through the same full-D dot and FP32 XOR reduction before own per-query `m/denom`; all V-D output channels are updated and normalized independently. Frozen and candidate SHA are `7edda9ee01216cc42436301302db6de528b70c8bc36cf1b789ee17604c878774`, parent is `e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31`.

## Actual sequential timing
Ordered original six shapes `(1,16,2048,64),(1,16,4127,64),(1,8,8192,64),(1,8,8191,128),(4,8,1024,64),(2,8,3000,64)` on physical GPU7. Original unmodified scorer, 10 warmups and 15 timed CUDA-event medians, 128MiB L2 flush, seed 2026. All process exit 0.

| run | six original-shape medians (ms) | geomean ms | high-clock selected SM MHz / power W |
|---|---|---:|---|
| R29-first | 0.820704 / 1.736960 / 1.974784 / 3.038304 / 0.662304 / 1.214112 | 1.3790305491331991 | 2422 / 124.40 |
| R29-repeat | 0.821536 / 1.741376 / 1.977888 / 3.035840 / 0.659936 / 1.212608 | 1.3789134134429015 | 2422 / 132.32 |
| R23-parent-first | 0.819968 / 1.741952 / 1.976640 / 3.042592 / 0.663776 / 1.217184 | 1.3811166507527800 | 2422 / 126.10 |
| R29-child | 0.823392 / 1.742720 / 1.978368 / 3.037760 / 0.658880 / 1.212608 | 1.3794424665105267 | 2422 / 112.095 |
| R23-parent-again | 0.817184 / 1.736000 / 1.972064 / 3.037312 / 0.660480 / 1.213120 | 1.3767039869233720 | 2422 / 105.42 |

Every range in the high-clock selected samples is exactly 2422 MHz. Raw samples are mostly idle at 180 MHz, as compilation/setup dominates sampling duration; full raw median power values are 37.87,37.14,37.14,32.75,32.75W. Clock event reason states include NONE (`0x...0`) and clocks idle (`0x...1`). These are asynchronous NVML observations, not a claim of locked clocks or per-trial consistency.

## Five-way assessment after test
- Scheduling/computation: unchanged, and no speed improvement beyond noise was observed. R28/R27's microstructural changes did not create a basis to join or approximate separate keys here.
- Memory: explicit read-only scalar `__ldg` has no meaningful benefit on this RTX PRO 6000 sm120 workload. Existing const loads can already use a read-only path; this three-shot measurement cannot establish a consistent improvement. It also does not imply an architecture-wide rule outside this measured scope.
- Communication/overlap: not applicable and not changed.
- Quality: same local/selected union and causal caps, verified on five public reference cases. No irregular-behavior liberties, precision reduction, packed misaligned load, or shared normalization introduced.
- Decision: R29 not_promoted. Three child geomeans span 1.3789134134429015 to 1.3794424665105267ms. Arithmetic mean of two controls is 1.3789103188380758ms. Even the best child is 0.000224423937% slower; worst is 0.038591898631% slower. Original canonical check.py is not run for this slower/non-improving branch; no canonical/full-shape PASS is claimed or needed for rejection. R23 is preserved as parent in source and trajectory. Global target <0.072ms remains unmet and future optimization must continue from validated R23.

## Harness closure
Launch issues were local runner/path mistakes, not failed kernel timing attempts. Direct host runs of the exact original `score_candidate.sh` produced all five successful run sets. No invalid initial empty files are counted as evidence; no earlier immutable measured run was overwritten. See `harness-events.md` for details, including local SyntaxError attempt caused by mistakenly invoking the bash helper under Python before any GPU execution.

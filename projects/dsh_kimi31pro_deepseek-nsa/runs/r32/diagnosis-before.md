# R32 reduction-tree experiment

Parent: R23 `kernels/deepseek_nsa/candidates/r23-iter-ptr/solution.py`,
SHA256 `e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31`.
Candidate: R32 `kernels/deepseek_nsa/candidates/r32-down-tree/solution.py`,
SHA256 `426b6ff2d332f6921a134f353f7e39017d80de07e0c9bc9edc63ee3b6ea26ec9`.

## Hypothesis and actual source change
R23 computes all local partial qK products of an actual selected physical key,
then symmetric XOR folds them together. R32 replaces this one inner reduction
with `shfl_down_sync` folds followed by one full-warp lane-0 broadcast.
It changes only the communication order of the completed full-D dot belonging
to that one physical key. Input types/values, `sqv[r]`, K/V stepped addressing,
first/end selected/local semantics, private m/denom and separate V-D
accumulation are retained from R23. No other key's dim or another V output
channel is used to form the current key's score.

This does **not** adopt the failed half-key R24, query-pair R21 or Q16 WMMA
materialization of R31. The latter was numeric-correct after repairs but
about 2.86x slower than R23, not promoted. The hypothesis remains a native
performance question even though scalar semantics are equivalent. The XOR tree
may already be preferable on SM120: resource inspection of **parent** shows
46 registers for D64 and 55 for D128, stack/local=0; that alone is not a new
register bottleneck proof and **no valid R23 inner-assembly dump was yet
captured from our investigation**, so I do not claim extra SASS diagnostics.

## Firsthand evidence already collected
Original `tools/smoke_candidate.py` on physical GPU7 with exact R32 source hash:
```
SMOKE 1 64 0.0 0
SMOKE 65 64 3.814697265625e-06 0
SMOKE 127 64 0.0 0
SMOKE 129 128 0.000244140625 0
SMOKE 513 64 0.000244140625 0
R4_SMOKE_PASS
```
Only the ordinary public reference/tolerance was used, not any lifted
threshold, no alternative scorer and no other model source or trace.

Original `tools/score_candidate.sh`: baseline **R23 parent** completed
original `benchmark.py` with process_exit=0. Actual per-shape median_ms:
[0.831168,1.749536,1.984800,3.044960,0.662880,1.215648].
The child (R32 hash correct, original scorer) completed with process_exit 0
and medians [0.878208,1.866144,2.107808,3.099072,0.712256,1.306560],
which is slower on every single shape in this first parent/child comparison.
The second parent is required to compare any algorithmic regression with the
actual clock/power observations. No claims about a constant or locked boost
are allowed; only raw NVML logs decide the frequency context.

Cannot yet conclude promotion, speedup or canonical PASS: those are gated
on full original six median geometric mean plus a genuine original canonical
same-frozen-SHA `check.py` all-shape PASS. Candidate canonical has not run.
Prior `RESULT:OK` only means the native benchmark driver ran. The initial
permission/cwd transcription failures were not benchmarks and cannot be
assigned runtime measurements or confused with kernel regressions.

Goal remains strict original full six-shape geomean < external leader
0.072 ms, not just a legal candidate. This experiment is pending the closing
parent's measured results, logs, clock information and dashboard evidence;
not a completion claim.

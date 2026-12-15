# C47 numerical gate passed; full-MoE staged weights rejected

Date: 2026-12-14 UTC, physical RTX PRO 6000 GPU5 UUID. C47 is a screening
branch; it did not replace the official C40 entry point.

## Isolated contract

`isolated_variant.cu` and `test_isolated_verified.py` are the executed reduced
gate. The equal-computation `variant.cu` only scopes the original `namespace`
as `c47_isolated`; this does not change its math.

- 56 random-input cases pass zero mismatches under `0.08 + 0.08 * abs(ref)`:
  rows 1/3/16/17/31/32/33 across natural N 128/129/256/257/512 and K
  64/128/256/384/512. Both staged and explicitly prepacked paths are tested
  wherever applicable. Most accumulations are bitwise equal to cuBLAS; larger
  cases have small FP32 reduction-order differences.
- The packed input is separately constructed as
  `[N/16,K/16,16(k),16(n)]` and unpacked asserting exact bitwise roundtrip.
- `isolated-memcheck.log`: 0 errors. `isolated-racecheck.log`: 0 hazards.
- The original failed N129 tail logs are retained. An incorrect initial test
  that passed natural `[N,K]` into the packed API is also retained and is not
  evidence of a kernel defect. Invalid N tail conversion was fixed in the test
  before the recorded successful sanitizer executions.

## Full routed screening

`compare_full.py` compares frozen C18 T>1 mainline with `full_variant.cu`.
The same wrapper with WMMA disabled is asserted bitwise-equal to C18 before the
new kernel at each shape. All five C47 outputs are also bitwise equal.

| T | C18 first (ms) | C47 staged (ms) | C18 repeat (ms) | C18/C47 |
| --- | ---: | ---: | ---: | ---: |
| 512 | 8.978880 | 38.214046 | 8.969120 | 0.23496 |
| 1000 | 9.268032 | 64.027229 | 9.269920 | 0.14475 |
| 2048 | 10.075936 | 116.295647 | 10.046624 | 0.08664 |
| 4096 | 11.328480 | 221.793442 | 11.326976 | 0.05108 |
| 8192 | 17.736736 | 431.440125 | 17.722240 | 0.04111 |

Ten warmups, 15 measured CUDA-event samples, sequential 128MiB L2 zero flush.
Actual per-expert max row counts are 32/56/107/194/386. The time regression
grows with grouped row counts, so the low-level packing gate does not justify
productionizing this K-loop/staged-Moe structure. No packed-MOE performance
claim is made. Stop this branch, not the formal below-target optimization goal.

No original checker or original six-shape benchmark was run for C47. The best
confirmed score remains C40 **0.0890**, below the required strict **>0.1440**.
The offline artifact `dashboard.html` is not updated here; re-export from the
repository root for the synchronized HTTP dashboard data.

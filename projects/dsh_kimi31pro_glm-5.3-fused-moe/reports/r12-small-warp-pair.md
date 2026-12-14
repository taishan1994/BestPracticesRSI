# R12: warp-per-expert weighted-down

R12 is confined to changing the R7 `small_weighted_down` CUDA kernel: four
warps now process different expert roles instead of nine full-block reductions
with a separate 18 KiB hidden shard. The per-role scores are reduced within
warps, then accumulated in FP32 with exact current caller routing weights,
including the shared expert. The large-token path and gate/up remain R7.

## Numerical evidence before promotion

Actual cached references at T=1,7,129 generated no tolerance violations: all
`bad=0`, maximum absolute error at T=129 was `0.03125`. This is a development
gate, not a substitute for the complete original check.

## Actual paired timings

See `runs/r12/paired.json`. All three T=1 pairs matched SM/MEM at 2280/12481 MHz:

| Pair | R7 ms | R12 ms | ratio |
| --- | ---: | ---: | ---: |
| 0 | 0.613600 | 0.385632 | 1.59115x |
| 1 | 0.612160 | 0.384416 | 1.59244x |
| 2 | 0.624352 | 0.386080 | 1.61716x |

The T=512 fallback retains its R7 arithmetic. Three pairs were accepted (near
1.0x), and one unmatched sample was rejected and retained, not silently dropped.

`runs/r12/resources.log` verifies the SM120 `small_weighted_down` kernel uses
40 registers, stack/local=0, and reported shared usage=1060B. The gate/up is
unchanged. Source SHA: d338e9f4c59f8edc512a53d4ceff24d9d84197db10b9d80634ee4e6ad40b36fc.

## Gate status

R12 completed the full frozen `check.py` with `PASS` and full native six-shape
benchmark with `peak_fraction=0.0846` (`RESULT: OK`) — see `check-pass.log` and
`benchmark.log`. This is the new global best at 8.46%, still below the published
11.30% target. Actual T=1 native time is 0.383104 ms versus R7's 0.598720 ms;
T=4096 remains 12.534208 ms / 148.029 TFLOPS. These verify the isolated kernel
optimization, not an imagined input-keyed shortcut.

# R16 measured outcome

Final source-locked isolated run: `evidence-final-complete`; container `ba687ce8df8d47e26e96ceccbbe47a7a2d165c55b419b45c9a57c93abcc1dfc7`, physical GPU5 `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`, exit 0.

| ctx / decode | tok/s (original median of five) | wall s |
| --- | ---: | ---: |
| 2048 / 64 | 4436.541 | 0.0144 |
| 8192 / 64 | 2300.880 | 0.0278 |
| 32768 / 32 | 1691.947 | 0.0189 |
| 131072 / 16 | 547.499 | 0.0292 |

Geometric mean = 1753.5862778 decode tok/s, peak_fraction = 0.0350717256. Raw wall is printed by original benchmark at four decimals; R16 computed output times are all compatible with that rounding.

The original check output `PASS` covers 42/123/456 × check shapes and C8192. The separate own direct R14 audit compares complete hidden/K/V across new addresses, renewed weights, same-address changed caller noise and hidden, repeated calls, start boundaries 0/1023/1024/1025 and KV tails, zero steps, plus invalid ranges/noise. All passed.

Power telemetry follows the actual container across the whole protocol: 1163 sampled rows, specified 1-second sampling method, UUID throughout; mean arithmetic power 323.100 W, maximum 400.49 W. No clock or power-limit changes.

## Decision
Valid implementation and complete performance measurement, not a target-beating result. Host dispatch alone yields no material verified gain over R14; nonzero prefill is outside the benchmark timing and unchanged. End-to-end bottleneck shifts back to attention memory traffic and dense launches. Do not reduce math, cache results, bypass layers or introduce graph/specialization based on the ineffectual scheduling result.

## Control-plane history
Early own graph-stale collision, compiler vector `.device()` error, control command quoting, and one extra old-controller duplicate were recorded/contained. The final single-controller single-CID repeat is used here exclusively; no runnable unrelated GPU worker is touched. No new performance assertion depends on those partial runs.

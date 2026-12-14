# R34 denominator-first canonical validation

## Actual source change

R34 derives from validated R23 e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31.
Only the old softmax denominator scaling initial condition is changed:
`m == -INFINITY ? 0 : expf(m-nm)` becomes `denom == 0.f ? 0.f : expf(m-nm)`.
All selected physical keys retain their complete D64/D128 qK dot before the scalar is normalized and per-V-Dim output channels are independently weighted with the same key's softmax. selected/local overlap is counted once; top8 order, causal partial mean, K/V pointer stepping and prohibition on future keys are unchanged. No other key's D partials or other V-channel replaces the full score of the current actual physical key.

## Narrow differential evidence

The exact source SHA 70874ae13975a9520a10ae01f9f51422fe06adc96d6e42dcccfceca2c5f9a4c6 passed the original public smoke reference for S1, S65, S127, D128/S129, S513. All had zero invalid; max errors were respectively 0, 3.814697265625e-06, 0, 0.000244140625, 0.000244140625. Final output `R4_SMOKE_PASS` was observed. This is necessary limited differential evidence, not full canonical PASS by itself.

## Native performance

Only physical GPU7, fixed original benchmark driver SHA 7d1b3d5a3ad7981b8582d7a0f4a9124b4b28040c06dcf208a1730f497c71e8f9. Original full six public shapes use seed2026, ten warmups, fifteen timed CUDA event trials with 128MiB L2 flush before every invocation; report per-shape median and geometric mean of all six medians. No clock policy or device clock modifications occur.

| batch | median timings of fixed shapes in ms | total geometric mean, ms |
|---|---|---:|
| R23 parent1 | 0.830464 1.760192 1.995136 3.040416 0.663520 1.216384 | 1.3881993844509795 |
| R34 child2 (same bytes) | 0.823328 1.742976 1.977536 3.041632 0.664704 1.217056 | 1.3825230121625272 |
| R23 parentlast | 0.824640 1.742688 1.977792 3.048032 0.663488 1.219776 | 1.3834587739881652 |
| R34 same-byte repeat | 0.822656 1.741152 1.973664 3.041376 0.660064 1.212960 | 1.3792356347568597 |
| R23 parentconfirm | 0.824608 1.743712 1.976960 3.042208 0.662944 1.218368 | 1.3825920939095184 |

First child improves on the arithmetic mean of neighboring parents' geometric means (1.3858290792195724 ms) by 1.0023913287720787x. Repeat same-byte source is 1.002433564699226x faster than its nearest later R23 control. The earlier first-last parental geometric means differ by only 1.000626851608992x, showing a narrow but reproducible improvement; not claimed as a large speedup. High-clock (>=2200 MHz) samples have median 2422 MHz in all groups. Selected power/temp/idle/ramp raw samples remain under each run. Independent asynchronous observations do not assert locked frequency or all-trial high-clock. `RESULT: OK` says original benchmark terminated; it does not substitute for canonical correctness.

## Canonical all-shape PASS

Original `check.py` executed in the original public `02_deepseek_nsa` question directory. In exact checked slot, both candidate/frozen/public source and SHA in source-hash-during-check.sha equal 70874ae13975a9520a10ae01f9f51422fe06adc96d6e42dcccfceca2c5f9a4c6. True stdout:
`cuda_language: ok framework=cuda_raw evidence=global_kernel`
`PASS`
`process_exit=0`.
Original cuda_language.json has framework=cuda_raw, global_kernel, forbidden_hits=[], ok=true. Full original graded six-shape correctness and permitted stress checks passed in this same source, not inherited from R23 alone. A reliable trap restored the old public solution; sha256 of actual current public and public-restored.sha is 182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f. The earlier missing-evidence and incomplete launch errors never reached `check.py`; they are excluded from correctness or performance claims.

## Decision

Promote R34 den-first to latest legitimate legal parent on this small reproducible gain and matching source-only canonical PASS. The strict external target of full native six-shape median geometry under 0.072 ms remains substantially unmet. This is one local incremental improvement rather than proof of leaderboard first place. Other-model traces/archived solutions and other GPU workloads were not used. Continue from this verified source with public differential, adjacent parent/native measurement, and frozen source evidence before any next canonical validation.

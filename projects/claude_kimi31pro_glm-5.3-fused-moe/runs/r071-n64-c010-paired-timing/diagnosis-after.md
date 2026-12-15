# R071: one bounded local N64/C010 paired timing diagnostic

## Outcome

The single authorized local comparison completed with child/launcher exit 0. All six T values,
in the original order **4096, 4127, 1, 8192, 512, 1000**, completed the comparison tool's
ordinary nominal BF16 correctness check for both models. Each retained nominal check reports
`ok (atol=0.08, rtol=0.08)`; maximum absolute error was 0.03125 except T=1, where it was
0.015625. This is not another official correctness gate and does not replace R069 native54,
its nine route/state audits or the R070 direct-SO memcheck.

There are **900 local CUDA-event timing samples**: 450 per model. There were also 60 warmup
calls and six nominal calls per model. Thus this comparison executed 516 C010 forwards and
516 N64 forwards, plus six reference forwards. Packing is the original wrapper's lazy cached
pack operation; it does not reduce the real full routed/shared computation. No extra timing
rounds were appended after observing any result. The result contains every raw timing,
pre/post clock bracket and all nine ineligible rounds.

## Independently verified admission and local ratios

`analyze_paired_v1.py` recalculated every pre/post `(sm_mhz, mem_mhz, event-reason)` state,
every per-round 15-sample median, the original compatibility flags and every speed ratio from
raw telemetry. It agreed with the original comparison on all 30 rounds. A shape is treated as
an admitted **paired local diagnostic only when at least three of its five rounds are wholly
compatible**. This is deliberately stricter than treating the original result's presence of
one eligible round as a final shape-level result.

| T | Compatible rounds / 5 | Geometric mean of retained C010/N64 ratios | Preregistered conclusion |
|---|---:|---:|---|
| 4096 | 2 | — | Inconclusive; two retained ratios were 0.971895 and 0.981056 |
| 4127 | 4 | **0.977562** | Small repeatable N64 slowdown |
| 1 | 5 | **1.009893** | Mixed near-parity rounds, ranging from 0.988522 to 1.048429 |
| 8192 | 0 | — | Inconclusive; no retained-round ratio |
| 512 | 5 | **0.993838** | Small repeatable N64 slowdown |
| 1000 | 5 | **0.986226** | Small repeatable N64 slowdown |

There are 21 compatible rounds and nine retained ineligible rounds. All compatible brackets
reported SM=2422 MHz and memory=12481 MHz. Ineligible brackets include varying SM clocks and,
on some T=4096/8192 rounds, additional raw event states `0x0000000000000400` or
`0x0000000000000004`. These codes are preserved rather than assigned unverified causal labels.

All compatible T=4127 per-round C010 medians were 10.427936–10.448128 ms and N64 medians
10.670208–10.701248 ms. All compatible T=512 C010 medians were 8.905824–8.910432 ms and N64
medians 8.950752–8.980640 ms. All compatible T=1000 C010 medians were 9.033216–9.061536 ms
and N64 medians 9.156672–9.190560 ms. T=1's median behavior is not uniformly one-sided:
C010 was faster in some rounds and N64 in others. T=4096/8192 raw medians are still present in
`paired-analysis-v1.json` and `paired-result-v1.json`, but are not promoted into shape-level
performance claims.

Because two shapes have fewer than three compatible rounds, **no overall six-shape ratio is
reported**. No selected subset is substituted for the official six-shape geometric mean.
These are simultaneous local diagnostic ratios against this project's own C010, not TFLOP/s,
official performance or official peak_fraction. Clock brackets are point samples, not locked
clocks or continuous frequency proof. Local C010 medians also must not be spliced with the
different official fixture's older per-shape absolute medians.

## Host adaptation and object identity

The first v1 preparation stopped on a pre-existing C010 `build-local/lock` before importing
torch, launching the comparison or executing any CUDA work. It is preserved as a zero-forward,
zero-timing host preparation failure. The lock owner/staleness are not invented; no lock was
read, deleted, awaited or modified by the corrected staging.

The second staging uses the original comparison source and original Python solution wrappers,
with a documented import-time-only redirect of `torch.utils.cpp_extension.load` to exact
retained SO files. It accepted only the expected baseline-then-candidate calls. Actual module
`__file__`, sole CUDA source, canonical build directory, CUDA/object/SO hashes and physical
masked device identity were checked. The retained C010 object/SO hashes are
`3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f` /
`4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6`; N64 is
`92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e` /
`7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c`.
The original Model, weight pack/cache/state handling, workspace, forward and comparison timing
loops remained unchanged. This host-only diagnostic loader is not an official evaluator
change, and the official benchmark was not called at all.

The staged process independently checked masked ordinal 0, physical UUID
`d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`, SM120 and 188 SMs. The original comparison
source verifies one masked device and UUID; the explicit SM-count guard is documented in
`diagnosis-before-erratum-v1.md`, not retroactively attributed to that original tool.

## Decision and limits

**N64 is not promoted as a broadly faster replacement for C010.** Three sufficiently admitted
shapes are slower; T=1 is mixed and near parity; two shapes are inconclusive. The earlier low-N
padding versus extra-tile/reload tradeoff remains a hypothesis, not a demonstrated dynamic
cause. There is no new DRAM/L2/stall/achieved-occupancy measurement, no justified
shape-selective hybrid and no evidence here of the required improvement over the official
public threshold.

The next useful technical step is an independently scoped, same-input phase/kernel attribution
on this project's own C010/N64 execution, before inventing another architecture or tile change.
It must not use another model's optimization trace. No such profiling, more timing or official
evaluation was performed in this round.

Official best remains **C010 = 0.0967**. N64 official peak_fraction remains null. There is no
C011, no new official trajectory point, no commit/push and no N192 execution. Official
trajectory SHA256 remains
`e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`.
`knowledge_refs` and `knowledge_uses` remain empty; no other model's or project's optimization
trace was used.

# R071 preregistration: authorized local N64/C010 paired timing only

## Permission and boundary

The explicit interactive answer selected **“允许本地配对计时（推荐）”** on 2026-12-15.
This is authorization for one bounded local N64/C010 paired diagnostic, **not** authorization
for official benchmark execution, C011 creation, a trajectory point, commit or push. A stop
hook is not used as timing permission. This plan was created before any timing driver run.

The authorized six official T values remain in the original order
**4096, 4127, 1, 8192, 512, 1000**. Ten warmup calls **per model per shape**, five alternating
AB/BA rounds, fifteen timed calls **per model per round**, and a 128 MiB L2 flush plus
synchronization before every timed call. Use CUDA events; both before/after SM, memory clock
and event-reason samples must agree within a round for admission. At least three compatible
rounds per shape are needed to report that shape's diagnostic speedup. Any failure to meet
three is inconclusive within this five-round plan: no backfilling or repetition for a better
result. Keep all raw timings and ineligible-round data. Clock brackets are observations, not
a locked or continuously certified frequency guarantee.

Use the existing unmodified `benchmarks/tools/compare_moe.py` protocol. It computes an
ordinary nominal reference comparison before timing each T; formal N64 native54 and nine
Python-wrapper route/state audits remain R069 evidence and are not being replayed for a
21-minute stress pass. Independent direct-SO memcheck is R070; this remains true even though
this phase uses each original Python cache wrapper. No changed checker, tolerance, benchmark,
timing function, input generator, shapes, reference, evaluator or timing admission rule.

## Exact identity and host preparation

Baseline is the project's own C010:
`benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda`.

Candidate is the project's own N64:
`benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype`.
No C011 directory/object/candidate is created, and no other project's or model's trace,
benchmark result or solution is used.

The comparison tool resolves each build path through `.resolve()`. Prepare new directory
symlinks under R071 named `frozen-import-layout/baseline` and `candidate` to the exact
retained build directories, respectively R027 `build-local` and R068 `build-n64-sm120-v1`.
This lets the unmodified comparison tool load the original Python wrappers from their
original source paths while resolving `KERNELBENCH_BUILD_DIR` to the already retained
objects. It neither renames the extension nor rebuilds from copied sources. If a pre-existing
JIT lock is found, abort rather than delete it or wait for an unrelated lock.

Pre-/post-process guards bind actual hashes, not filenames:

- N64 CUDA: `2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba`
- N64 solution: `747f024c9e68734f2212a7a8f69a3a896cd7b25b85f0304b01841ed777c834ca`
- N64 object: `92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e`
- N64 SO: `7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c`
- C010 CUDA: `e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296`
- C010 solution: `2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2`
- C010 object: `3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f`
- C010 SO: `4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6`
- unchanged shared reference: `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`

Use `run_logged.py --env CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36
--env TORCH_CUDA_ARCH_LIST=12.0 --env GLM_MOE_VERBOSE=0`. The comparison program verifies
one masked CUDA device, SM120/188 SM identity and physical GPU UUID before timing. Do not
modify source/SO/object timestamps or contents to force a cache hit. Post-process hashes
must be identical or the whole run is rejected as unbound.

## Hypothesis and evaluation

The actual CUTLASS problem is `GemmCoord(4096, route_count, K)`; M is hidden channel and N
is route rows. N64 changes only the two TB_N=128 declarations to 64 (plus module description).
Therefore a low route-count group may have less N padding, while a larger group may pay more
N tiles / weight reloads. This is a hypothesis, not a measured cause or occupancy/L2 claim.
A brief naming mistake in the preceding preparation commentary was retracted after checking
this exact mapping; no candidate or observation was changed for it.

For each sufficiently admitted shape, report the per-round median C010/N64 ratios and their
geometric mean. If all six have at least three compatible rounds, optionally report the
geometric mean of those six per-shape diagnostic ratios. These are **paired local speedups**,
not official TFLOP/s or official peak_fraction. Do not apply official FLOPs to this diagnostic,
invent a C011 score or promote a hybrid. Source identity, raw outputs, clocks, invalid rounds,
raw logs and driver/tool/source hashes must remain independently auditable.

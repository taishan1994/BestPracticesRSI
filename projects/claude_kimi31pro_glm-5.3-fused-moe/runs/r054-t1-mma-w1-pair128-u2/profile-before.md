# R054 independent postmortem profile plan, before profiling

## Scope and non-goals

R054 completed its frozen H20 run: 18 numeric records passed, 5 AB/BA rounds and 150 timing samples were retained, 4 rounds passed the clock-boundary check, and the joint time gate failed. The following profiling is a separate diagnostic, not a rerun or replacement of H20 and not an official score. No existing timing sample or raw report will be edited or deleted.

Profile only the exact R054 timed object and the unmodified local C010/reference. Do not fetch or inspect another model's optimization trace. No source, weight, reference, tolerance, route, or protocol edits are allowed in this diagnostic.

## Fixed setup

- GPU fixed with `run_logged.py --env` before CUDA import: `CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`, `TORCH_CUDA_ARCH_LIST=12.0`.
- Load `runs/r054-t1-mma-w1-pair128-u2/build-probe-v1/t1_bf16_mma_w1_pair128_u2_v1.so` through the frozen/canonical driver after checking its source hashes and object hash against `probe-build-result-v1.json`.
- Seed 2026, T=1, real current route ids, all 8 routed plus the shared expert, BF16 storage and FP32 accumulation. Only weight-only BF16 fragment preparation occurs before the measured calls.
- Check actual outputs are finite. Ten warmup calls per implementation, then 15 explicitly NVTX-labelled calls per implementation in AB order inside each profile iteration. Keep the original call sequence and every traced kernel.
- Capture Nsight Systems CUDA and NVTX traces with sampling and CPU context-switch tracing disabled. No profiler overwrite option. Record the actual tool version, launch sidecar, raw report, exported database, parser logs, hashes, and SM/MEM clocks before and after the profile-labelled calls.

## Extraction and interpretation

Use the exported database read-only. Associate kernel correlation ids with the explicit NVTX labels; if this cannot be done without guessing, fail the extraction and retain the raw evidence rather than assigning phases heuristically. Preserve all kernel rows for all labels. Extract the four R054 custom kernels using their compiled symbols and report per-call durations and all labeled kernel counts. Do not infer a missing phase from a sum or use kernel execution time as the whole forward latency.

The trace is a profiling observation, not a locked-clock production benchmark. Report its clocks and environment as captured. A separate optional Nsight Compute counter attempt may be made only after this trace. If counter permissions or kernel replay fail, record that result and leave hardware-counter fields null. No DRAM bandwidth, hit rate, stall or active-occupancy-utilization claim is allowed without the corresponding successful measurement. Logical weight bytes divided by time is explicitly not measured DRAM bandwidth.

No formal correctness records, formal H20 timing samples, native54 completion, production candidate, official six-shape result, official peak fraction, or Dashboard trajectory point can be created by this diagnostic alone.

## Stop conditions

Stop on source/object mismatch, physical-device mismatch, a profiler failure, an invalid actual output, an incomplete trace, ambiguous NVTX/correlation mapping, or missing custom-kernel launches. Do not rerun to select favorable samples. Read the actual logs and raw database. A diagnostic failure does not change the already-completed H20 numeric and timing outcome.

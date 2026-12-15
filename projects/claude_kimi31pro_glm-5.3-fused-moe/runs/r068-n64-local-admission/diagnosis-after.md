# R068 / H40 closeout: independent N64 passes local numerical/cache admission

## Exact object and change

A new `01_glm52_fused_moe_n64_prototype` was built once under
`build-n64-sm120-v1`. Against C010, exactly the default GEMM and PairReducingEpilogue
threadblock shapes changed N128 -> N64; the only other source change is the pybind
module description. CUDA SHA256 is
`2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba`.
Object SHA256 is `92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e`;
extension SHA256 is `7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c`.
Official reference/check/benchmark/problem/shapes hashes match the pinned originals.
All frozen N192/N128 files and the official trajectory remain unchanged.

The actual N64 W1 and W2 grouped kernels have 254 registers, STACK=0, LOCAL=0, declared
SHARED=1024. Each isolated function has 64 static BF16 `HMMA.16816.F32` instruction
occurrences and no LDL/STL. These are resources/static instructions, not achieved occupancy,
dynamic instruction count, bandwidth, cache hit rate, stalls or speed.

## Real local numerical admission

`unit_n64_v2.py` loaded the new solution through its ordinary Python Model/cache wrapper,
with true state_dict parameters/inactive groups. Its unchanged `numeric_stress_context`,
nominal tolerances and `check_correctness` source determined acceptance. Launcher exit 0
and raw `SUMMARY passed 130 130` correspond to:
- **131 actual N64 forwards**; **130 recorded reference-matched checks**.
- One extra valid first output was poisoned on purpose for output independence; it is a
  forward without a separately appended reference-matched record, explaining 131 vs 130.
- 121 numeric cases: 13 Ts {1,2,127,128,129,191,192,193,511,512,1000,4096,4127} x
  seeds {42,123,456} x official nominal/small_hidden/large_hidden, plus four deliberate
  zero/negative/duplicate-route/255-inactive-expert cases.
- Four same-model T/workspace switches, one fresh-output/prior-preservation case and
  parameter-version, new-weight-address, load_state_dict and module-_apply invalidation.
- All recorded outputs finite and all checks pass. Large-hidden absolute errors, reaching
  2.0 at some shapes, were judged with the unchanged case-specific official function and
  tolerance, not reinterpreted as an absolute-0.08 test. No numeric stress/check/tolerance
  modification or score is claimed.

This is a **local** gate and does not include official T=8192. It is not native54, official
correction process, memcheck, promotion candidate, official six-shape score, C011 or a timing
experiment. `timing_samples=0`. CPU wall bookkeeping in the driver is not a CUDA measurement.

## Five-direction interpretation

- Compute: all local real route/top-k/full-precision work passed. This rejects numeric
  non-admission for N64, unlike N192, but does not attribute or fix N192.
- Memory/layout: the actual packed layout and routing remain C010-compatible. N64 may
  reduce padded token arithmetic while changing reload/reuse; no measured traffic is available.
- Scheduling: by construction only both TB_N declarations changed. No actual clock, occupancy
  or grid-duration advantage is asserted.
- Overlap: no new overlap or streams were introduced; dependencies and combine remain serial.
- Communication: no GPU-GPU communication. Existing device-side metadata avoids host counts
  as in C010; no new host-device timing claim.

## Next gates and preparation records

Preserved preparation mistakes are pre-execution host issues, not failed CUDA repetitions:
the first preparer expected the wrong module-doc ending, and the generated v1 unit used
`build_result` before defining it. v1 source generation/compile/v2 unit are separated and saved.
No repeated rejected forward was used to find a favorable result.

An unchanged native full six-shape check and independent route/state audit are justified next,
still with no timing. Required memory-safety and then matched timing remain separate gates:
this round does not admit a candidate merely because numeric and static gates pass.
Official best remains **0.0967**, trajectory SHA256
`e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`;
neither 0.1440 nor 0.1500 has been exceeded. `knowledge_uses=[]`; no other model/site trace,
evaluator modification, commit or push.

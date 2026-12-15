# R063 / H36 closeout: C010 staging control passes; host-lock interruption retained

## Actual C010 result

The corrected direct-SO v2 driver completed one real C010 forward on the required GPU UUID.
It used the same T=1/seed42 inputs, same GPU-weight seed/RNG state (2026), separate 0xFF poison
and workspace layout as R062, genuine full packed weights, unchanged full reference and the
official nominal checker. The retained N128 C010 source/object/extension identities were
verified before import; no source edit, compile, object overwrite or N192 forward occurred.

`memcheck-v2.log.launcher.json` records exit code 0. Raw sanitizer output is exactly
`ERROR SUMMARY: 0 errors`, with no recompilation warning and no invalid-access diagnostic.
All 36,864 gathered-XG BF16 values match the nine repetitions of the real one-token input;
zero elements are poison 0xFF. W1 hidden has 18,432/18,432 finite values, W2 down
36,864/36,864, and final output 4096/4096, with no NaN or Inf. The full reference is finite
and the unchanged official nominal check returns true: `ok (atol=0.08, rtol=0.08)`.
Raw little-endian BF16 bit files for all four stages and the reference are retained.

This is one passing **diagnostic control**, not a new C010 official run, original 54-case
correctness certificate, performance measurement or score. It proves that the v2 staging
and memcheck workflow can execute and observe real C010 results. Its 10.93-second launcher
wall interval includes instrumentation and model packing, not a kernel timing sample.

## Host interruption and corrected entry point

The original v1 `torch.utils.cpp_extension.load` route stalled on the pre-existing empty
`r027-c010-device-groups-lda/build-local/lock`. v1 never printed the before-forward marker and
had no result or stage files. The entire R063 task tree was stopped, checked absent and its raw
null launcher exit record retained. `interruption-v1.md` and `preflight-lock-v1.json` record the
observed host state without claiming a completed process exit, unknown lock owner or GPU error.

V2 directly imports the hash-pinned retained SO under its actual extension module name. A
reference Model instance is used solely as the four-tensor BF16 parameter container; the driver
then invokes the genuine extension `pack_weights` and `forward` functions on real routing and
workspace. Therefore v2 tests the retained CUDA extension result, **not** the Python C010
cache/load wrapper. The lock and all historical objects were left intact. This driver correction
is not an official-evaluator rewrite and must not be mistaken for a production replacement.

## Interpretation and limits

C010's clean control rules out a universal failure of the new staging, finite predicates or
memcheck under these conditions. R062's all-poison N192 intermediate observations and its
recompilation warning are therefore candidate/condition-specific evidence, not proof of a
particular register, epilogue, scheduler or memory defect. The normal uninstrumented N192
execution must be evaluated as a distinct bounded diagnostic before claiming an instrumentation
effect. Repetition is not for a faster/cleaner timing answer; no candidate timing is allowed.

R061's frozen N192 remains rejected. No native54, full correctness, nine audits, timing,
C011 or new official point. Trajectory remains C001=0.0908, C004=0.0939, C008=0.0953,
C010=0.0967; SHA256 `e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`.
`knowledge_uses=[]`; no external model/website traces, evaluator modification, commit or push.

# R064 / H37 closeout: identical output, invalid staging ownership, no timing

## Real execution and recovered saved bytes

The native launcher used the required GPU UUID, frozen N192 solution/source/objects and no
sanitizer. Exactly one N192 Model forward completed synchronization and printed the AFTER marker.
The original driver then failed on a per-row XG comparison: it compared a flat `(36864,)` BF16
slice with a `(4096,)` input rather than reshaping XG `(9,4096)`. Launcher exit is 1. That host
serialization fault is not a CUDA fault. No subsequent run of the N192 forward took place.

`recover_result_cpu_only_v1.py` did not initialize CUDA. It regenerated the official CPU input
with only `torch.default_generator.manual_seed(42)` (expert IDs match R062), read the already
saved BF16 files, and called the unchanged official check on those saved outputs. Its exit is 0.
The reference is finite. Actual output has 1344 finite and 2752 NaN values; the official result is
`false: solution contains NaN`. The saved output, all three stage buffers and reference bits are
byte-for-byte identical to R062. This is one diagnostic run under the new GPU-weight sample, not
R061's original-weight reproduction and not a new formal correctness certificate.

## Critical ownership correction

On inspection, R062 and its R064 derivative allocate a standalone poison workspace but never
register or pass it through `sol._workspaces`: the call `sol(*inputs)` causes Model to allocate a
separate internal workspace. Therefore the previously observed all-0xFFFF XG/hidden/down files
are from a workspace not supplied to this N192 forward. They **cannot diagnose gather, GEMM,
pair mapping or epilogue behavior** in the actual N192 workspace. R063 explicitly passed the
workspace to the low-level extension, which is why its staging observation has a valid binding.

The correctly evaluated N192 model output still contains NaNs, but diagnosing that result from
unbound stage bits was invalid. No invalid access, clean memory check, launch omission or
particular pair-epilogue defect has been established. Instrumentation has not been shown to
modify N192 because its actual intermediates were not observed in either R062 or R064. The
preserved intermediate comparison is an observation of the unbound poison workspace only.

## Next bounded diagnostic

R065 will import the same retained SO, use the same input, genuine full packed weights and a
separately poisoned workspace, and call the low-level N192 `forward(..., workspace)` explicitly.
One forward; it must inspect actual inverse/count/metadata if necessary and the real output.
No wrapper-cache admission, numeric stress, memory-safety claim, pairwise timing or candidate
revival is implied by fixing the observation driver.

Official score remains C001=0.0908, C004=0.0939, C008=0.0953, C010=0.0967. Timing samples=0,
formal six-shape results=0, candidate_created=false, C011 not created, knowledge_uses=[].
No evaluator/reference/checker edits, other-model traces, commit or push.

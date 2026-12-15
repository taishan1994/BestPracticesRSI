# R062 / H35 closeout: sanitizer warning and poisoned intermediates; no invalid-access diagnosis

## Actual executed observation

The repaired host driver was syntax-checked before execution. The original frozen N192 source,
object and extension hash assertions passed. `memcheck-v1.log.launcher.json` records the required
GPU UUID and `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck --error-exitcode=99`,
with process exit code **99**. Exactly one real N192 T=1 forward completed and synchronized;
reference computation and the unchanged `check_correctness` also ran. Weights were new GPU-seeded
weights with recorded RNG state and are not represented as R061's CPU-generated weights. The
official-shape routing still contained eight distinct routed expert IDs plus the shared expert.

The unchanged checker returned **false**, `solution contains NaN`. The reference output was
entirely finite. The candidate output had 1344 finite and 2752 NaN BF16 values out of 4096.
Its first 16 nonfinite samples have bit pattern 0x7fff. This is an independently observed bad
output under this diagnostic, not a successful official correctness result, timing result or
new official score. There were zero timing samples and no C010 baseline timing was run.

## Sanitizer interpretation — not a clean memcheck

The complete raw log has only one `CUDA API Warning` diagnostic:
`Selective device code recompilation in progress.` Its host backtrace reaches the driver's
BF16 finite predicate (`bitwise_not`) at `stage()` line 95, after the printed candidate forward
synchronization. The final line is `ERROR SUMMARY: 1 error`. There is **no** `Invalid ... access`
diagnostic in this log. Therefore this run does not establish an invalid read/write, and its
nonzero error-exit code must not be rewritten as a clean memcheck result either. The specific
meaning and any effect of the recompilation warning on the earlier kernels is not established
by this observation. No permission or sanitizer check was bypassed to manufacture exit zero.

## Saved stage values

The diagnostic allocated and filled its real CUDA workspace with byte 0xFF before packing and forward.
forward. Raw little-endian BF16 bit files were preserved for each stage:
- `gathered_x`, [9,4096]: all 36,864 elements have bit pattern 0xffff and classify as NaN;
- `w1_hidden`, [9,2048]: all 18,432 elements have bit pattern 0xffff and classify as NaN;
- `w2_down`, [9,4096]: all 36,864 elements have bit pattern 0xffff and classify as NaN;
- `output`, [1,4096]: 1344 finite values and 2752 NaNs; nonfinite samples are 0x7fff.

Those are observed returned buffer values after synchronization, **not** proof that all custom
kernels did not run, nor proof that a particular GEMM stage generated NaN. In particular, an
unconditional shared-row gather followed by a still-poisoned XG makes an unqualified attribution
to the N192 pair reducer unjustified. Initcheck was not used, so no uninitialized-access claim
is made. `diagnostic_completed=true` reports only that the instrumentation driver finished; it
is not a candidate pass. The root causes of R061 and of this instrumentation warning remain open.

## Protocol, scope and next decision

H35 supplied neither an invalid-access diagnosis nor a clean memory-safety pass. The R061 frozen
N192 source remains rejected and was not edited, recompiled or timed. H34 was not revived; no
native54, nine audits or official six-shape run took place. Official trajectory remains
C001=0.0908, C004=0.0939, C008=0.0953, C010=0.0967, SHA256
`e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`. No C011 exists.

Before modifying pair mapping or claiming a GEMM mechanism, a new bounded control may compare
the already-correct C010 object under the same memory-check/staging conditions. It must have its
own preregistration, preserve the earlier log and not repeat N192 to search for cleaner values.
An independent C010 control cannot itself be a new score or admission of N192.

`knowledge_uses=[]`; no other model/website optimization trace; no evaluator edit; no commit/push.

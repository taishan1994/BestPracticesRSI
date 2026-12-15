# R064 / H37 preregistration: one uninstrumented N192 staging observation

R061 failed at the finite-output prerequisite with original weights. R062's new-weight
memcheck observation returned NaNs, poison in all saved XG/hidden/down bits and one selective
recompilation API warning, so no invalid access was diagnosed. R063's C010 SO control under
the same staging and sanitizer conditions wrote all nine real XG rows and finite hidden/down,
matched the full reference and returned zero sanitizer errors. The N192 root cause remains open.

## Hypothesis and boundary

H37 asks whether the frozen N192 object's **normal** execution (no compute-sanitizer injection)
produces different actual XG, W1 hidden, W2 down or final-output bits/counts from R062's
memcheck execution under the same new-weight/seed/workspace-poison/input conditions. This is
one execution-condition control, not an improved candidate, a timing window or an attempt to
get a favorable repeat score. There is no H34 revival.

## Fixed execution

1. Verify the exact frozen N192 solution/reference/CUDA hashes, R061 object and extension hashes,
   required UUID and SM120. Load the retained object via its existing build directory as in R062;
   no source edit, changed compile flags or new binary, no lock removal, no C010 source change.
2. Repeat exactly the R062 host initialization sequence: GPU constructors under seed 2026,
   strict `load_state_dict` from ref, separately allocated workspace filled 0xFF before genuine
   weight packing, then T=1 official inputs from seed 42. This is not represented as R061's
   CPU-generated weight sample. Do not change the reference, full route weights or tolerance.
3. With **no sanitizer, profiler or other code-injection wrapper**, execute one N192 forward,
   full reference output and `torch.cuda.synchronize()`. Launch through `run_logged.py --env`
   to preserve raw stderr/stdout and actual exit code. There is no timing call.
4. Save raw little-endian BF16 bits and finite/NaN/Inf counts for XG [9,4096], hidden [9,2048],
   down [9,4096] and output [1,4096]; compare XG directly with nine repeats of the true token.
   Also call the unmodified official nominal `check_correctness`, not a custom substitute.
5. If a CUDA error interrupts execution, preserve the traceback and partial files without
   assigning a numeric success. A process exit is not a memcheck pass. No sanitizer was run in
   this stage, so this cannot establish memory safety or a production memcheck promotion gate.
6. One and only one uninstrumented N192 forward is permitted. If its output is finite/correct,
   this still does not invalidate R061 because the weights differ; stop rather than resampling
   until a failure appears or the desired cleaner output is observed. If nonfinite, report bits
   without claiming a particular epilogue/tile mechanism from counts alone.

No C010 runtime is included in this process, no real DRAM/occupancy/timing claims are made,
no native54, six-shape official benchmark, nine audits, C011 or candidate promotion is admitted.
Any further instrumentation-isolation or source repair must be separately preregistered and
preserved as a new object/diagnostic. `knowledge_uses=[]`; no other model/website traces,
evaluator modification, retained-object overwrite, lock deletion, commit or push.

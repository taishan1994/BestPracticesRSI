# R062 / H35 preregistration: bounded N192 memory and stage-output diagnosis

R061 is closed and registered. The N192 static gates passed, but one actual first case
`T=1, seed=42, nominal` did not return an all-finite output. H34 timing was never started.
This new round is **not** a candidate revival, official correctness or performance experiment.

## Question and limits

Does one real N192 forward exhibit a detectable invalid access under CUDA memcheck? Which
actual valid-row intermediate buffers are finite: gathered x, W1 hidden, W2 down and final
output? Does that observation narrow the failure to a stage or provide no such evidence?

Do not infer invalid memory solely from NaN/Inf, do not claim any kernel phase timing, do
not repeat old R059/profile timing and do not use logical bytes as cache or DRAM observations.
No repair is admitted by source-level reasoning alone. A clean sanitizer/finite sample would
not invalidate R061 because weight generation and workspace poison differ here; any
non-reproduction must be reported rather than retried to obtain the desired result.

## Fixed diagnostic

1. Assert the exact R061 source, retained SM120 object and extension hashes before import.
   Do not recompile or edit the frozen prototype, reference, checker or timing source.
2. Establish the required GPU UUID via `run_logged.py --env` before any CUDA usage.
   Under `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck --error-exitcode=99`,
   run the application driver directly; do not profile all unrelated processes and do not
   touch hardware counter permissions. This is one bounded real forward, not a timing run.
3. Input distribution uses official `reference.get_inputs()` with T=1 and seed 42 as before.
   Weights are freshly generated on GPU from explicitly recorded RNG state/seed, then copied
   to N192 using `load_state_dict`. These are **not claimed to be the same CPU-RNG weights**
   as R061. Parameter shapes and real routing are unchanged, eight routed + one shared.
4. The explicitly allocated workspace is filled with 0xFF before packing/forward. This is a
   diagnostic uninitialized-storage poison, not an input/result shortcut. Packing remains the
   genuine weight-only work outside the one candidate forward. No output cache or changed
   computation is added. Reference output is computed separately using the unchanged model.
5. After completion, save the raw BF16 bit patterns and per-stage finite/NaN/Inf counts for
   the 9 real gathered rows, 9 W1 hidden rows, 9 W2 down rows and one output row. There are
   no claims about padded/tail rows beyond addressing safety. Record nonfinite index/value
   samples without claiming all such positions are identical. Keep all tools' raw failures.
6. Evaluate the actual output with the unchanged `check_correctness` and nominal tolerance
   in addition to a separately recorded finite predicate. If a sanitizer or CUDA error
   interrupts the run, preserve the error log and stop rather than skip later stages as a
   success. No C010 timing baseline and no repeated retiming window are involved.

The diagnostic script's process exit describes completion of the instrumentation, not a
passing candidate. A memcheck error exit and any exception will be recorded as such.
After the first observation, do not resample N192 just to obtain cleaner output.
No candidate, C011, official trajectory or score is authorized. `knowledge_uses=[]`; no other
model/website optimization trace; no evaluator edits; no commit/push.

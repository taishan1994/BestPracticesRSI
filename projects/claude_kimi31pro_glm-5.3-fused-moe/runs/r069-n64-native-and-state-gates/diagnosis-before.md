# R069 / native correctness and independent route/state gates for N64

## Preregistered scope

R068 is local-admitted only: 131 true N64 forwards and 130 reference-matched records,
including 13 shape boundaries × three seeds × three stresses (117), four additional
seed-987 special-route cases and nine state/output checks. Its manifest is
`fb0605f86e692eb0468b1d004c67996dbc2ac1bb65a7d7355c2308180b7a5544`.
R068 did **not** include T=8192, native54, the independent nine audits, N64 memory-safety,
matched timing or official score. This round closes the two named correctness gaps, not
all promotion gaps. Sanitizer/memory-safety and timing remain outside this round.

## Exact immutable inputs

Use the already-built N64 SO SHA256
`7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c`, object
`92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e`,
CUDA `2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba`.
Only the two C010 TB_N declarations changed N128 -> N64. No source, object,
checker, reference, stress, tolerance or timing protocol changes are allowed.

Create a fresh `R069/native_problem` by byte-preserving the seven pinned source files.
Run **unchanged** `check.py` in this new directory (not the original problem directory):
six official shapes in order `4096,4127,1,8192,512,1000`, each at its full T, seeds 42/123/456,
all official numeric-stress contexts and unchanged case-specific tolerance. Successful
completion implies 54 solution/reference comparisons under the complete checker loop.

If it fails, stop; do not rerun seeking better output and do not start audits. If it passes,
run the existing independent `benchmarks/tools/audit_moe.py` in a fresh process:
`covered_tail`, `single_token_single_expert`, `skew_all_routes_one_expert`, `empty_expert_255`,
`same_address_changed_values`, `new_address_same_values`, `new_request_preserves_old_output`,
`same_address_changed_weight`, `new_address_new_weight`. These are nine distinct checks,
not repeats of native54.

## Boundaries and evidence

Only the selective CUDA env UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`
and standard build/settings env are supplied via `run_logged.py --env`; in-process ordinal 0.
Hash every original/copy source, official dependency, audit tool, script, raw log, launcher
and result. Check hash identity before and after. Do not run `run_eval_pipeline.py` because
it unconditionally proceeds to `benchmark.py`; instead use a scoped driver that never includes
a benchmark command. No CUDA-event timing exists in this stage. Wall elapsed bookkeeping is
not a performance sample. Memory-safety/sanitizer does not run here and C010's old memcheck
never substitutes for N64's.

If both gates genuinely pass, N64 is eligible for **separate memory-safety validation**, not
automatically admitted to timing. No C011, no trajectory point, no performance inference
from padding or resources, no old N192 repetition and no other model/website optimization trace.
Official best remains 0.0967; both 0.1440 and 0.1500 are strictly exclusive targets.

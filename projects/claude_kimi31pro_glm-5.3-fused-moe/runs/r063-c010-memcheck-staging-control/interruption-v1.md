# R063 v1 pre-forward interruption and v2 loader correction

`memcheck_stage_control_v1.py` was syntax-checked, then launched under the preregistered
application-only sanitizer command at 2026-12-14T17:46:18.923579+00:00. After ten minutes the
Bash tool returned it to a background task. Inspection at about ten minutes elapsed found the
raw `memcheck-v1.log` contained only `========= COMPUTE-SANITIZER`: there was no
`BEFORE_REAL_FORWARD` marker, `AFTER_REAL_FORWARD` marker, numeric result file or raw stage file.
The background process tree was stopped with TaskStop; a subsequent exact-path process query
returned no remaining R063 processes. The launcher's null `exit_code` and null `finished_at`
are preserved because its parent was stopped before writing the final record. An exit status is
not invented after the interruption.

The original v1 import invokes `torch.utils.cpp_extension.load()` against the retained C010
`build-local` directory. Host inspection found a pre-existing zero-byte `lock`, mtime
2026-12-14 16:47, and `.ninja_lock` at the same time. The main Python thread was in
`hrtimer_nanosleep`; no compiler/ninja child was present. This is consistent with the extension
FileBaton waiting on a stale lock, not with a slow C010 grouped GEMM. This is the diagnosed host
cause of the wait; the identity of the process that left the lock is not established. No current
compiler child was terminated and no external agent's files or processes were touched.

The retained object also contains several older SM cubins along with SM120 while its current
`build.ninja` records SM120-only flags. This is a retained historical-build fact, not proof that
another architecture executed, a candidate modification, achieved occupancy or performance
evidence. No such static listing is used as a score.

The extension object SHA256 and frozen C010 source identities remain exactly those checked by
v1. To avoid changing R027 or the unknown lock owner, v2 will use an independent
`importlib.util.spec_from_file_location('glm52_moe_c010_device_groups_lda', retained_so)` loader.
It will not invoke the JIT build wrapper, delete the lock, copy or overwrite DLL contents, or
change source. For this one-deep diagnostic, the ordinary reference Model class provides the
four BF16 parameter tensors; after strict state_dict copy v2 explicitly calls the retained
extension's genuine `pack_weights` and `forward`, with the same poisoned workspace as v1. That
is the same extension computation reached by C010 `Model.forward`, not a new solution, new
evaluator or new numeric shortcut. It does not test C010's Python cache wrapper and this
limitation must be stated. The v1 Python cache/build route has zero admitted candidate forwards.

Only after this host correction is syntax-checked may the single C010 control forward be run.
No N192 retry, timing, production candidate, C011, native54, nine audits or official score is
admitted by this loader repair. Invalid/warning logs and the original v1 files remain retained.

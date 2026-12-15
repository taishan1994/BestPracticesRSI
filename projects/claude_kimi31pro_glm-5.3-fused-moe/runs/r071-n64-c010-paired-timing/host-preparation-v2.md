# R071 host preparation v2: pinned direct-SO loader after zero-CUDA lock guard

## What actually happened before this correction

`guard_and_run_paired_v1.py` stopped in `prepare()` at its explicit C010
`build-local/lock` assertion. The lock already existed. Its owner and staleness are unknown.
It was not read, waited for, removed or touched. No symlink layout, preparation JSON,
comparison result or timing summary was created. No `compare_moe.py`, torch import, extension
load, model construction, reference forward, CUDA event, clock query or official benchmark
ran. There were **zero C010 forward calls, zero N64 forward calls and zero timing samples**.
This host-fixture failure must not be classified as a kernel failure or a performance result.

## Bounded correction

Use `direct_so_compare_stage_v1.py`, a host-only import-time adapter in the local diagnostic
child. It temporarily redirects only `torch.utils.cpp_extension.load` while the existing
`compare_moe.py` imports each original `solution.py`. For each request it checks the original
extension name, sole CUDA source path/hash, canonical build directory and exact retained SO
hash, then imports that SO with `importlib.util.spec_from_file_location`. The original JIT
`load` function is restored immediately after comparison, including exceptional exit.

This adapter creates no extension, performs no compilation and neither deletes nor waits for
either JIT lock. It accepts only the two expected requests in baseline-then-candidate order;
both actual module `__file__` paths and SO hashes are checked and saved. Original Model,
pack_weights, state-dict, workspace, cache wrapper and forward source still execute unchanged,
as do all functions of the original comparison tool, including its nominal checks, input
creation, clock brackets, warmup, event timing and admission logic. The only changed host
behavior is avoiding JIT lookup/rebuild and supplying an already frozen native module.

The comparison source is not edited, `benchmark.py` is not called, and no official timing
entry point or evaluator is modified. This is a **local paired diagnostic**, not an official
benchmark, a formal candidate or a claim that the full PyTorch import chain was untouched.
The adapter is explicit evidence, including all original load keyword arguments.

## Timing terms: deliberately unchanged after the zero-forward host failure

The sole timing attempt remains the fixed six T values **4096, 4127, 1, 8192, 512, 1000**,
in that order, with ten warmups per model/shape, five AB/BA rounds and fifteen timed samples
per model per round. At least three wholly compatible rounds per shape are needed for a
per-shape result; otherwise it is inconclusive. No added rounds, selective repeats, dropped
ineligible samples or official-score conversion is allowed. The raw comparison result and
all ineligible rounds remain as emitted by the original tool.

Original C010/N64 CUDA, Python wrapper, object and SO hashes; the fixed comparison source;
the fixed official trajectory and R070 manifest are guarded immediately before and after the
child. R071 v2 has new driver/preparation/log paths, while the single bounded timing result
remains `paired-result-v1.json` (no previous timing result existed). No C011, trajectory
point, commit or push is authorized. N192 stays frozen; neither its source nor its diagnostics
is used. No other-project/model trace is used.

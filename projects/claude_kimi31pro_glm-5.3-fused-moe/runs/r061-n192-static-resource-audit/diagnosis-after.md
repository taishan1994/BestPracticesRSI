# R061 / H33 closeout: static gates pass; N192 rejected at its first real numeric case

## Exact object and static findings

The independent SM120-only build compiled the already-frozen N192 prototype once, in
`build-n192-sm120-v1`, without using an R027/R060 model build directory. Source identities
remained:
- CUDA `ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726`.
- solution `e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b`.
- object `7dd4cb8451e4c787d600b11d8003dc69be2ecc6fb124822412a78a60c6a4b165`.
- extension `0bd5859f93df55d02f478a45cb501dfc35a996e56102a14ea3b8a22d7092cc1b`.

The actual grouped W1 pair-reducing and ordinary W2 kernels both use
`GemmShape<128,192,32>`, 244 registers, `STACK:0`, `LOCAL:0`, static `SHARED:1024`.
In their separately isolated SASS functions there are exactly 64 `HMMA.16816.F32.BF16`
instructions per kernel (128 across those two functions), and no LDL/STL opcode. These
are static instruction counts, not executed dynamic counts or speed evidence.

The host-only compile-time type probe instantiated the exact source pair epilogue and the
actual ordinary grouped kernel. Its launcher records the required UUID environment before
program startup and devices. Results:
- N128 ordinary/pair SharedStorage = **65552 B**, 128 threads, 512 B accumulator fragment/thread.
- N192 ordinary/pair SharedStorage = **81936 B**, 192 threads, 512 B accumulator fragment/thread.
- visible device 0 under the fixed UUID: maximum shared memory per block opt-in = **101376 B**,
  registers per SM = 65536, SM count = 188.

Thus the declared shared allocation fits the opt-in attribute. Static-resource gate H33
passed in `resource-audit-v1.json`. This does not establish achieved occupancy, cache/DRAM
traffic, stalls, numeric output correctness or faster execution. R060 H32 was never marked
admitted and no DRAM counter bytes were obtained there or here.

## Real GPU result and required rejection

After static checks passed, `unit_n192_v1.py` used the unchanged reference, the actual
`numeric_stress` cases, fixed GPU identity, real full BF16 weights and all eight routed
inputs plus the shared expert. The very first case, `T=1, seed=42, nominal`, executed one
real N192 forward. Its returned output failed `torch.isfinite(output).all()` in the
preregistered numeric checker. It must **not** be inferred that every element was NaN/Inf,
nor that the reference was wrong, nor that the root cause is known.

`check_correctness` was not reached for this output because the prerequisite finite-output
assertion failed. `unit-result-v1.json` therefore records one actual solution forward, zero
reference-matched passes and no timing. Its 0.84065-second driver-section host elapsed
value is not a CUDA timing result. No later boundary Ts, small/large stress seeds,
duplicate-route/inactive-expert cases, parameter-version/address invalidation, `_apply`,
output/workspace switch checks were reached. The T=1 input contains its required one
actual token; no custom 15-row T=1 work shortcut was used or credited.

H33's ordered stop/reject rule applies: this N192 source is rejected as a production
candidate. It does not become a pass merely because the object compiles, has zero spill
reporting, has fewer registers than C010 or uses an allowed shared-storage extent.
There was no full official 54 correctness, no native54, no memcheck, no nine audits, no
production candidate and no independent six-shape official result.

## Conditional timing never started

`timing-gate-preregistration-v1.md` and its conditional driver were prepared without
launching them for either candidate or parent. They require the full numeric gate to pass;
it did not. H34 has **zero timing calls, zero timing samples, zero A/B ratio**, no status as
a performance success/failure and no C011. Its Python syntax preparation is not execution.
The failed N192 source has not been edited or retimed to seek a more favorable window.

## Preserved preparation and host-helper errors

- Type-layout v1 incorrectly used `device::GroupedGemm`; the correct device class is
  `device::GemmGrouped`. Its failed source and log remain.
- Type-layout v2's `PairShapeOnly` stub lacked the actual OutputTileIterator Element type;
  the stub was not treated as equivalent to the real source.
- Type-layout v3 preparer had a whitespace/suffix assertion before successful CUDA
  execution; it did not alter the frozen prototype.
- Type-layout v4 also extracted a `PairEpilogue` alias depending on the unavailable global
  `GemmKernel`. v5 extracts only the actual class and instantiates each N independently.
- `type-layout-v5.log` and its exit-0 launcher record the successful *host-only type
  measurement*, not a candidate forward or timing experiment.
- `unit_n192_v1.py` itself was prepared and corrected before execution. Official reference,
  stress/correctness source, check, benchmark, shapes and problem metadata remained at
  their hash-pinned identities. There is no official-evaluator rewrite or package-path hack.

The first real output failure supplies no confirmed root cause. A future, separate
investigation must obtain actual memory or output-stage evidence before attributing it to
the six-warp epilogue, its predicates, or grouped scheduling. It must not silently repeat
these failed tests as a timing success claim.

Official trajectory remains C001=0.0908, C004=0.0939, C008=0.0953, C010=0.0967; its
SHA256 remains `e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`.
Neither exclusive 0.1440 nor 0.1500 is exceeded. `knowledge_uses=[]`; no other model's or
website's optimization trace, no evaluator modification, no commit and no push.

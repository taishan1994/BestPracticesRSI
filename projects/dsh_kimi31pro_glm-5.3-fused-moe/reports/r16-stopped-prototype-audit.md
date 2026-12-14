# R16 WMMA Prototype: Known-Failing Prototype Audit

**Decision:** stop the R16 WMMA prototype; do not enter it into the global
native score or make it a successor of R12.

## Accepted evidence

- `candidates/r12/solution.py` remains the accepted full candidate. It has
  original check PASS and full six-shape roofline geomean **8.46%**.
- Prototype source `.cu` files were actually compiled for sm120 (GPU6),
  but this proves only syntax/toolchain, not mathematical coherence.

## Actual negative findings

1. A standalone down WMMA cell initially had the wrong B table reading.
   An isolated proposed B-address edit restored exact integer `[14,4]`
   and max absolute difference zero in that cell. That is not enough to
   certify the whole kernel or model.
2. The older multiexpert helper supplied only five source tokens although
   the kernel needs[A,16] per-expert routing layouts. A separately constructed
   complete [5,16] test still failed with large errors; the input-contract bug
   is not being concealed by calling it an algorithm speed problem.
3. In the owner-specific `runs/r16/owner-diagnostic.log`, raw experts
   `0,1,17,131,255` all exhibit large per-row gate/up errors (roughly 0.27–0.41
   in that diagnostic). Hidden/down values were also not correct in the
   independent multiexpert probe (`MULTI_GU=7.9375`, `HIDDEN=19.0`,
   `DOWN=6.172616004943848`).

Consequently the prototype does not have validated matrix-expert routing,
valid SwiGLU/down semantics across the real experts, or usable scatter output.
There is no qualified performance measurement and no reason for a full
original numeric gate or leaderboard claim.

## Diagnostic lessons to retain

- A small integer Matmul cell can check a local B-operand address rule, but
  it cannot replace full owner/tile and weight-layout verification.
- Never certify a fused kernel just because the function exists or `.so`
  was created. Check explicit routes, owner stride, raw w1/w2 aliases,
  physical GEMM fragments, valid/tail maps, scatter destination, and module
  packaging together.
- Keep the script/ref dtype and per-active-expert `source_flat` shapes aligned
  with actual production. Don't let help functions silently reshape or
  bypass default source everyGPU thread split.
- Exact inputs and all current expert weights are required every forward; no
  memoized outputs, data-dependent stale cached results, caller-phase bypass,
  or transfer from another model traces.

See `knowledge/failures/wmma-owner-layout-validation.md` for retained
operating cautions. After this audit, resources belong to the verified R12
baseline and measured conservative mid-shape improvements, not this failing
WMMA path.

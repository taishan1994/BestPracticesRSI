# R30fix before original GPU7 reference validation

Date: 2026-12-12. Parent: R23 `e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31`. Exact proposed source before this continuation makes additional changes: `kernels/deepseek_nsa/candidates/r30-q16-mma/solution.py`, SHA256 `6d165a844cacd88881dfacbf7de25d2633176b36f968b1730628d1949926f9c6`.

## Static findings on the lead's focused edit
- `kT[d*64+localKey]` is `[embedding][local key]` with row stride 64. `i` is `localKey*16+(i%16)`, so every local token and each current `dc*16+d` embedding is initialized independently for every `dc` and 16-token panel (`kn`). No uninitialized region is intentionally provided to a fragment.
- The focused B call `kT+kn*16*16` selects embedding `4*kn` as B's row0 under this physical layout, rather than the intended `dc*16` first embedding; later calls extend the filled current-D chunk. Merely changing 256 to 16 is also insufficient: with token-contiguous 16-wide B elements, `kT+kn*16` still repeats current embedding row0 with token kn*16. A correct test must independently stage each current-D,16-token B chunk through its physical source coordinates; no pointer-base-only hypothesis substitutes for validation.
- In PV, the current fill already obtains `kk=kt*16+i%16`; the appropriate staged target is `vT[d*64+kk]`, while B base `vT+kt*16` supplies the physical first key of that chunk. Adding `kt*16` a second time in the staged address would be an additional indexing bug.
- C stores and C reloads in `score` across D chunks need warp publication, not fragment-type promotion alone.
- No selector or R23 source change is part of a numerical repair. Equality of full-D, per-row selected/local masks, current-tail causal mean, own-row masks/denom and separate V channels remains mandatory.

## Installed provider and intended physical mapping
The existing captured installed CUDA header `runs/r30/provider/crt-mma.h` (lines 432-437) provides `matrix_a/matrix_b` BF16 16x16x16 row/col fragment and load types. Its implementation `runs/r30/provider/crt-mma.hpp` maps `matrix_b,...__nv_bfloat16,col_major` to BF16 load intrinsic with layout=1. The intended QK is A `[query][embedding]` row-major, B `[embedding][localToken]` col-major with physical ldm=64, C FP32 `[query][localToken]`. The focused fixture uses physical source `(dc*16+d)*64+localToken`; how B panels traverse it must be independently validated.

PV must be independently A `[query][localToken]` row-major, B `[localToken][outputD]` col-major, physical ldm=64, C `[query][outputD]`. The staged B base is `vT+kt*16`, while one 16x16 outputD chunk fills `vT[d*64+kt*16+kk]` for `kk in 0..15`.

## Five directions and expected cost
- Scheduling: Q16 grouping preserves selected union-block enumeration and per-row causal masks; padded WMMA rows cannot grant permissions to their entire union.
- Compute: raw BF16 WMMA with explicit FP32 resolve holds all D contributions before max/exp. It must reduce duplicate scalar key attention work if correct; actual improvement is unmeasured.
- Memory: repeated K/V staging can dominate. Four D64 or eight D128 chunks still cover every actual D component; no D reduction is allowed to manufacture speed.
- Communication/overlap: no inter-block communication is added. `__syncwarp` is a correctness publication mechanism and has a real execution cost; not performance evidence.
- Quality: original `tools/smoke_candidate.py` must print actual every-case max errors and invalid counts within `.1+.1*abs`, with root `PYTHONPATH=/workspace/upstream/kernelbench/benchmarks/cuda`; relevant source mounted from same project.

## Gate before timing
Upload exact source and run `tools/smoke_candidate.py` for S=1/65/127,D64 then S=129,D128 and S=513,D64. Do not freeze pass bytes, benchmark, swap public source or run canonical while any finite/error check fails. Measurements, clocks and canonical are null unless those gates actually execute.

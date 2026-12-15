# C46 narrow gate: packed-read values and addresses agree

Date: 2026-12-14 UTC. Isolated on physical GPU 5 (`CUDA_VISIBLE_DEVICES=5`).

This is a single reduced numerical gate, not an official correctness run or a
performance benchmark. The only activation is BF16 all-ones `[16,64]`; each
output feature sums exactly 64 raw BF16 weights. The host reference converts
the original `[feature,K]` values to FP32 and sums them in FP64. No routed
expert selection, multi-chunk reduction, or elaborate mixed layouts is tested.

The tested packed storage is `[N/16,K/16,16(k),16(n)]`, consumed by
`load_matrix_sync(matrix_b, ..., row_major, ld=16)`. A control uses the same
kernel with the original `[N,K]` weights and an actual col-major matrix-B
fragment with `ld=K`.

Command (from this directory):

```sh
CUDA_VISIBLE_DEVICES=5 python build.py > ones-build.log 2>&1
CUDA_VISIBLE_DEVICES=5 python test.py | tee ones64.log
CUDA_VISIBLE_DEVICES=5 compute-sanitizer --tool memcheck --error-exitcode 99 \
  python test.py > ones64-memcheck.log 2>&1
```

Final results:

- original BF16 weight sums vs natural WMMA: 0 / 2048 mismatches;
- original BF16 weight sums vs packed WMMA: 0 / 2048 mismatches;
- packed vs natural output: max absolute delta 0.0;
- compute-sanitizer memcheck: 0 errors.

`test.py` asserts the host packed-to-original recovery before CUDA runs. The
output writer includes `(group*16+row)*width`. The packed address is explicitly
`(warp*K16_BLOCKS+kblock)*256` with row-major B and `ld=16`. These corrected
contracts establish a usable low-level weight-fragment cache, not a claim that
all shapes, the full MoE, or latency goals pass.

Earlier failed logs are kept as debug history. An earlier dashboard rejection
is superseded once the actual repaired execution passes. The formal candidate
remains C40 at **0.0890**, below the strict **0.1440** target; no C46
performance result is claimed.

An additional isolated run repeated K64 four times (`K=256`) with exactly the
same all-ones value/path rule. It again got 0 / 2048 mismatches and 0 errors.
See `ones64-k-lifetime.log`; this is still not a shape coverage argument.

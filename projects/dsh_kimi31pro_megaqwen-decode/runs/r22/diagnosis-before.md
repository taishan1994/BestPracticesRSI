# R22: paired FP32 dot-tree hypothesis (pre-execution)

## Parent and only permitted change

R22 is the local, previously validated R21 source. The wrapper changes only the extension name to `rsi_mqa_r28_dual_pair_dot_v1`. `dot_fixed<N>` keeps `j=lane*8`, stride 256, one 16-byte BF16 weight load per lane per iteration, eight BF16-to-FP32 conversions, two FP32 float4 activation reads, and all eight real products. Only its arithmetic grouping changes to four FP32 two-product partials, two pair sums, and the pairwise partial addition before the existing loop-carried FP32 accumulation. Per-warp `rsum` remains xor shuffle 16..1.

The complete downstream function body, including global RMS worker mapping, separately shared gate/up input loop, GQA global warp-state merge, Q/K RMS, four-layer pointers, and every weight dimension, is asserted byte-identical to R21. QKV N=1024, O N=2048, down N=3072 remain real unfused row projections. No CUDA graph, lower precision cache, extra templates, or gate/up dot-tree rewrite is added.

## Five-way pre-execution analysis

- Computation: pairwise FP32 accumulation can expose independent add and FMA trees or can increase live-range/register pressure. Original per-row/per-lane data ownership stays intact.
- Scheduling: block/warp/row layout and full original context sweeps stay fixed; no scheduling change is claimed.
- Memory: traffic and conversion count are unchanged, so no bandwidth improvement is predicted merely from arithmetic parentheses.
- Communication/overlap: no cross-block synchronization is modified; the retained global GQA reductions and dot per-warp reductions remain intact.
- Hardware rate: MFU/MBU figures are not inferred in this single arithmetic experiment; no microprofile or locked-clock premise is used.

## Local static proof and original authority

A static mapping test enumerated every dimension for all 32 lanes for N=1024/2048/3072 and found exact unique complete coverage. It did not simulate CUDA output or substitute for the original checker. That checker emitted a full literal PASS before any benchmark began on this immutable compiled candidate. Post-check import helper failure was unrelated to numeric correctness and did not launch benchmark; the corrected same-cache benchmark later explicitly loaded the same unique generated CUDA content.

## Hypothesis and decision boundaries

The measured signal is the original scorer's five-trial median decode throughput at C2048/D64, C8192/D64, C32768/D32 and C131072/D16. Compare the direct fourth-root product with R21's raw 4592.208/2340.852/1699.505/554.961 in-run observation only. An unsuccessful result is kept as a real negative experiment. A positive single run is not automatically a stable speedup or a ranking. Original full multi-seed/C128/C256/C512 and long C8192 correctness must pass before any benchmark execution; the full four-shape benchmark completes only with those bytes. The original benchmark's numeric error helper is silent on each passing comparison, so final `PASS` is the exact reported gate; no invented per-seed max-error numbers will be substituted.

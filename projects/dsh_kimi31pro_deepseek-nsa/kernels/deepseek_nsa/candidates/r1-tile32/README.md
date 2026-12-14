# R1-tile32 — REJECTED BY INDEPENDENT STATIC REVIEW, NO BENCH

This was an unmeasured attempt to remove per-key shuffle chains from own R0.
It is **not** valid for correctness or performance promotion, and it has not
been run as a score.

## Exact blocking findings

1. `key=begin+lane` differs across lanes but each uses a different D fragment;
   a full-warp reduction then mixes different keys into a single score. There
   is no independent q dot k_j per key afterward. This is a false parallelism.
2. `take=selected || key>=end` without outer causal check accepts j>t at tail.
3. `for begin<t` excludes self for t=0 and skips tile holding t at multiples32.
4. V accumulators each hold channel `r*32+lane` but the final lane-tree sums
   those **different** output channels then broadcasts lane 0 for all D. It
   creates same-valued channel groups, not independent o[d].

## Invariant for future fast layouts

If retaining 32 independent keys, each key's full D dot is separately reduced;
no cross-key dot reduction is allowed. Per-output-channel V sum must use
matching variable/channel positions; merging only m/l leaves the numerators
unaccounted. Think slot ownership before adding shuffle code.

The currently validated small-reference representation is R0's warp-per-row:
all lanes work the same (ascending, causal, selected) key. Its dot is reduced
and broadcast; the row's shared online softmax m/l updates once per key; V acc
lanes stay with their own d. It is slow but an honest first local baseline.

To improve while retaining that, first measure phase times and instruction/
occupancy, not acceptance from a broken trick. R1 would need an entirely new
K-major or query-parallel tile representation, independently checked against
the public numeric oracle across original six shapes.

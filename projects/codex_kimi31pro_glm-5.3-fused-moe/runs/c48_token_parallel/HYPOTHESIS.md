# C48 falsifiable narrow experiment

C47 proved numerically correct B-fragment staging and then rejected full-MoE
per-16-row shared weight streaming. C48 does not extend that structure. It asks
if direct coalesced BF16 C40-style weight reads can amortize one loaded weight
across 16 rows in registers, without shared-memory barriers.

First screen actual [M,4096]x[4096,4096] and down-sized [M,2048]x[4096,2048]
at M=16 and the largest row count M=386. Reference is the same length cuBLAS
call, including its BF16 output (C48 cache uses FP32 output in this isolated
probe). Only 3 MiB input is used; weights are larger. Ten CUDA event warmups,
15 timed outputs, 128 MiB L2 flush before each call.

If M=16/M=386 are close to or faster than cuBLAS with all tested numerical
errors below 0.08+0.08|ref|, integrate with true active-expert rows. If the
direct form is far behind, permit only one bounded double-buffer change. If
that variant remains far behind, close the direct scalar family; do not claim
bandwidth optimality or add a giant prepack cache to this failed hypothesis.

No burned candidate write, original check, score, or trajectory point was
produced yet. C40 remains the last formal score 0.0890. C47 is separately
recorded as a failed complete-native screen with a useful reduced layout gate.

++# C48: direct register reuse is correct but below the promotion gate

Date: 2026-12-14 UTC, physical GPU5 UUID, CUDA 13.2.51. This was an isolated
native GEMM prototype after C47's full-MoE staging rejection, not an official
candidate. C48 never modified the formal C40 solution.

| Changed data flow | M,N,K | Row reuse, ms | cuBLAS, ms | cuBLAS/row-reuse |
| --- | --- | ---: | ---: | ---: |
| one vectorized B load in flight | 16,4096,4096 | 0.172064 | 0.053568 | 0.3113x |
| double-buffer B loads | 16,4096,4096 | 0.169408 | 0.052640 | 0.3107x |
| one vectorized B load in flight | 386,4096,4096 | 2.082720 | 0.078112 | 0.0375x |
| double-buffer B loads | 386,4096,4096 | 1.921472 | 0.077568 | 0.0404x |
| double-buffer B loads | 386,4096,2048 | 0.982592 | 0.055808 | 0.0568x |

All tested combinations of M=1/8/16/32/386/512, N=4096 and K=2048/4096 passed
0.08 + 0.08 * abs(ref). Maximum absolute FP32 difference across these probes
was 0.015637; this is not an argument that the slow kernel should be accepted.
Current binary runtime revalidation at M=386 also passed, which verifies the
source/up-to-date loaded identity rather than old output signatures only.

The first variant demonstrates that adding multiple accumulators by itself does
not provide enough independent memory requests. The second covers the single
prefetch-depth hypothesis; its 7.7% gain at M=386 is still 24.77x slower than
cuBLAS. Do not extend this direct loop with more row blocks or hide it under
an enormous packed cache or call it close to achievable DRAM bandwidth.

Stop the direct C48 family and retain source/logs. C40 remains official best
0.0890, far below required strict >0.1440. The separate C49 nvjet SM120 runtime
identity needs follow-up on the routed grouping problem, not this primitive.

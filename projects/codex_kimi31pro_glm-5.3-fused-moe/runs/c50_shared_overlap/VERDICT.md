# C50 shared/routed overlap fixed point

2026-12-14: experiments explicitly built local `runs/c50_shared_overlap/variant.cu`. This is an uncommitted shared-first helper, complete routed C40 parent, and event joins. It has no extra weights, quantization, expert drop, Triton, other-model traces, or modified evaluator.

All six compared T>1 shapes (512/1000/2048/4096/4127/8192) are bitwise identical to C40 T>1 source. C50 off also matches C40. T1 is unused here, and the shared-tensor issue was first diagnosed as width incorrectly [1,N,K] being read as dim0=N rather than dim1=N, before being fixed in c50_gemm.

|\ T\ | C50 off ms | on ms | off repeat ms | off/on ratio |
|---| --- | --- | --- | --- |
| 512 | 8.964672 | 8.909312 | 8.958688 | 1.006214 |
| 1000 | 9.265024 | 9.212000 | 9.266944 | 1.005756 |
| 2048 | 10.072896 | 9.857856 | 10.075680 | 1.021814 |
| 4096 | 11.328384 | 11.166208 | 11.338688 | 1.014524 |
| 4127 | 11.332128 | 11.185632 | 11.341760 | 1.013097 |
| 8192 | 17.694592 | 17.238176 | 17.904800 | 1.026477 |

Geometric-mean off/on ratio of these 6 times is 1.014619 (not peak_fraction, not official evaluation). Not yet promoted; repeat, source identity, memory contention/clock drift checks are required.

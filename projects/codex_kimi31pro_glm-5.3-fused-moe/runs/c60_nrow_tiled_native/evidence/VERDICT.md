C60 result: NO PROMOTION. True N=256 × M=64 child GEMM at all real experts and true
varying row tails was emitted by T/N grouped path; no change to expert pointer
or FP32 reduction. All six T>1 cases had first/repeat bitwise equality in screen.log.
Nevertheless every shape slowed: T512 9.382528 vs C50 8.901184; T1000 9.629760 vs
9.221632; T2048 10.272832 vs 9.882016; T4096 11.854528 vs 11.164480; T4127 11.868352
vs 11.176736; T8192 17.616096 vs 16.946176. N/M packing is not promoted into C61.
Do not call this a final official score, nor infer unsafe for later threshold N-only.

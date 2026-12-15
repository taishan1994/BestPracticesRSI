# C49 native-library diagnosis (2026-12-14)

Actual device is the task's physical GPU5 UUID. These are native/library
diagnostics, not official scores. No official input, weight, checker or C40
source was modified.

The C49 single-GEMM trace used the operation relevant to shared experts:
contiguous BF16 [M,K] @ [N,K]^T, FP32 accumulation, BF16 output:

| M,N,K | Observed runtime kernel | Kernel duration in this trace, us |
| --- | --- | ---: |
| 16,4096,4096 | `nvjet_sm120_tst_mma_128x16x128_2_32x16x128_tmaAB_splitK_TNNN` | 9.120 |
| 386,4096,4096 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_bz_TNNN` | 48.097 |
| 8192,4096,4096 | `nvjet_sm120_tst_mma_128x256x64_2_64x64x64_tmaAB_bz_TNNN` | 704.845 |

Every call really executed BF16 multiplication and produced finite output;
CUDA API tracing is in `timeline.nsys-rep` / `trace_cuda_gpu_trace.csv`.
Therefore the runtime does have native SM120 BF16 matrix instructions. Do not
misread the SM80-symbol grouped fallback profile or the source builder's
F8/F6/F4-only static assertion as no native BF16 support.

The third duration included an external fill of GPU5 memory up to about 85 GiB
and utilization up to 100% (observed across GPU4-7), not a standalone steady
performance result. Later potential C49 timings need fresh exclusive-like
conditions. In this environment `nvidia-smi --query-compute-apps` cannot see
those external owners. Do not terminate untargeted processes.

The single M=386 dense native kernel is not the 256-expert grouped workload.
Measure the latter separately; the huge M=386/shared improvement over the
fallback is only a possible optimization direction, not a scored overall claim.

C41/C49 device-array `cuBLASLt` grouped still returns
`NOT_SUPPORTED=15` at heuristic. The independent fix uploads both output
pointers and replaces its placebo zero reference by real CPU dot products;
the heuristic still rejects before matmul. This is capability incomplete, not
a numerical or latency result or a general hardware/algorithm impossibility.

Evidence: `probe.cu`, `profile-build.py`, `profile.py`,
`profile-build.log`, `nsys-profile.log`, `actual-kernels.csv`,
`lt_group/probe.cu`, `lt_group/device-array.log`, and `VERDICT.md`.

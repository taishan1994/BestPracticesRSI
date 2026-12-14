# R22: narrow FP32 paired dot tree — actual completed result

## Outcome

R22 implements the requested unique extension `rsi_mqa_r28_dual_pair_dot_v1` with the only CUDA functional edit inside `dot_fixed<N>`: four two-product FP32 partials (`pa`, `pb`, `pc`, `pd`) followed by `(pa+pb)+(pc+pd)` before the original loop accumulation. Eight real per-lane BF16-to-FP32 weight conversions and the current row/lane pointers, float4 a/b accesses, uint4 (16B) weights and `j=lane*8; j<N; j+=256` remain unchanged. No gate/up change, CUDA graphs, other-model data, low precision, XOR substitute, global merge change or cached result is introduced.

The actual original checker produced literal `PASS` before any performance benchmark: all seeds 42/123/456 at C128/D8, C256/D8, C512/D4 and seed 42 C8192/D16. Successful individual comparisons are silent in the unmodified original checker; therefore no fake per-case max-abs errors are quoted. The original BF16 tolerance (both atol rtol 0.08) applies.

After PASS, the original untouched benchmark ran on the same generated CUDA+wrapper names, loading `rsi_mqa_r28_dual_pair_dot_v1.so` with `ninja: no work to do`. It ended `BENCHMARK_RC=0`, `RESULT: OK`; all four original five-trial medians completed.

## Measured raw output vs own R21 in-run

| ctx/decode | tok/s R22 | wall s R22 | prefill s R22 | tok/s R21 | R22 vs R21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048/64 | 4556.944 | 0.0140 | 0.8080 | 4592.208 | -0.767909% |
| 8192/64 | 2329.231 | 0.0275 | 2.5800 | 2340.852 | -0.496443% |
| 32768/32 | 1706.335 | 0.0188 | 14.4500 | 1699.505 | +0.401882% |
| 131072/16 | 554.454 | 0.0289 | 122.8770 | 554.961 | -0.091358% |
| geometric | **1780.139423** | | | **1784.411874** | **-0.239432%** |

Direct geometric mean is `1780.1394233791486 tok/s` and normalized peak fraction `0.035602788467582976`. Original raw display `peak_fraction: 0.0356`. The 1000ms NVML run coverage has 1042 samples, SM 180..2430MHz (mean 2389.403071), mem 405..12481MHz, power 32.61..404.22W (mean 313.150077). No frequency/power locks or commands were applied; samples include compile, untimed prefills, IDL if any and check, not only score timing.

The mixed small deltas yield a small negative aggregate versus the R21 in-run reference. One such run is not enough to claim a robust regression or benefit; R22 is not promoted by this result. Nothing exceeds 4000 or establishes official rank. The arbitrary original `RESULT: OK` status is the unmodified benchmark's fixed fraction>=0.001 status, not a target claim.

## Provenance and final isolation

Local uploaded raw files were hashed: `solution.py` 6aadcca0fa71aaae8d8f0b5d6fd1a9f2fae3fa947074241f9dd6429f970a4f0a and `naive_kernels.cu` dbaeca0a4e464e3ebc22bd5fd91ac5d58c131cfa770da177d87459d10765bc8e. Torch generated input is its three standard include lines (69B) plus the exact R22 CUDA bytes; this hash is d63d380ef6186bff4d89fa50b7d7bbf99da1a39e3b3fb54f8d966cfffdfc25b9. `.so` hash 51ddffc651726213738ae848b250614384029a12539ca11b3b6bdc01e47b707f is recorded.

Benchmark CID `c6a15b54e8dad548d21fe4a1bd3813f6d0b1034e2e1f2fb5a7eca56a35ecc7f6`, owner Python PID 3886231, and explicit target UUID GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b are stored in `container-owner.log`. It ran exclusively on authorized physical GPU5 with the established flock and only the normal container runtime. End cleanup left GPU5 0MiB and no compute owner, lock released, without any other-GPU changes.

A set of launch helpers failed before actual performance. They generated no performance measurements. Original check's literal full PASS preceded a provenance helper import-path failure (`ModuleNotFoundError: No module named 'src'`); both are preserved in `check-original-pass-and-entrypoint-note.log`. A corrected benchmark-only helper rechecked all original bytes, same module and standard input and ran the unmodified full benchmark. Original `FIN_RC=1` and failed helper `BENCHMARK_RC=127` remain in `final-state.log` adjacent to final true `BENCHMARK_RC=0`; this distinction is not overwritten.

## Five-direction conclusion

Computation: FP32 arithmetic dependency tree altered only at eight-product groups, potentially negative through stores/livelimits/optimization; no fewer work or FP64 conversion. Scheduling: no row/lane/block/loop schedule modification. Memory: BF16 load per 8 real weights and each float4 activation consumed exactly as parent, so no memory-breed advantage claimed. Communication: dot warp rsum and GQA global state shuffle reductions intact. Merits: proper embedded original end-to-end check and benchmark, not just isolated ticks, reveals mixed small negative net result. MFU/MBU are not invented from a single semantic arithmetic edit.

No follow-up profile was post-hoc used to declare a micro-effect. The next kernel should be an independent case after deciding whether stable comparisons are worth this small measured difference.

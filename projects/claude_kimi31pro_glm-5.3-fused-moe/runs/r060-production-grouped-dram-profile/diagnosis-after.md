# R060 结论：计数器权限阻塞；N192 仅源码审计，未晋升

## Observed result

The independent SM120-only C010 build completed outside profiler injection in
65.18180688191205 seconds. Its extension and object SHA256 are
`cb60683dbd4709b7c2d7e6b7a10369f079e1d32908a44874ce7c87965055fdb3` and
`5ee8876ecde28a2cf4c18fd990f4b9c0c8e1efe03d06c32eeabb1b6ed778fc2f`.
The original C010 CUDA, Python and reference hashes were checked before import.

Profile v3, with application-only injection, completed four forwards (T=512 and
T=4096, one warmup and one measured forward each). Both input routing sets contained
256 unique routed experts. All four outputs had the required [T,4096] BF16 shape and
were finite. The complete driver is retained in `driver-result-v3.json`; these are
finite diagnostic observations, not reference-matched numeric passes.

Nsight Compute returned `ERR_NVGPUCTRPERM` for device 0. It did not return the selected
DRAM, duration or launch resource metrics. Consequently:
- measured combined DRAM reads for T=512 and T=4096 are **unknown**, not zero;
- H32's >15 GiB and >14 GiB tests cannot be evaluated;
- no read/write bandwidth, L2 hit rate, DRAM utilization or tile traffic claim is made;
- N192 is not admitted by H32 and is not a production candidate.

The profile-context event observations for the two measured forwards were 9.853119850
ms at T=512 and 11.178400040 ms at T=4096. They occurred after a permission-denied Nsight
attempt, with cache-control settings and a diagnostic driver rather than the official
benchmark. They are not official timings, formal paired A/B measurements, a selected
window, or a new peak_fraction. No rejection or promotion is based on comparing them to
C010's separately measured official table.

## Tool failures, not hardware-traffic conclusions

- Profile v1 rejected unsupported `--format` before CUDA import.
- Profile v2 used supported metric CLI but the default all-process profiling chain stalled
  in retained-build compilation. It had no collected GEMM metrics. The compiler wrapping
  shell remained idle while no active compiler child progressed. Terminating that attempt
  resolved the hanging tool chain; it did not select a preferable timing window.
- Precompiling the unchanged source outside the profiler succeeded in 65.18 seconds.
- Profile v3 explicitly selected application-only injection. This avoided the build-chain
  stall but exposed the independent hardware-counter permission denial.

The v2 profiling preparation unintentionally rebuilt in retained R027 `build-local`.
R027 `official-build` remained untouched. Final artifact hashes were rechecked after the
termination and are recorded in `source-validation-status.md`. No frozen source, raw log
or official result was removed or overwritten.

## Source-only N192 work

The successful strict host audit proves that the prototype differs from C010 at only CUDA
lines 31, 140 and 453: N128->N192 threadblock/epilogue shapes and descriptive metadata.
The Python extension name also differs. All official/reference/check/benchmark/shape files
are unchanged. The frozen prototype and solution match their canonical prototype copies.

The corrected host fragment enumerator covers every warp/instruction/lane output and both
members of each gate/up accumulator pair. It finds 8192 and 12288 logical positions for the
N128 and N192 cases. That does **not** establish actual GPU mapping, numeric behavior,
valid launch parameters, dynamic shared-memory size, active occupancy or performance.

All failed host preparation attempts and the successful audit log are retained. N192
compile count and forward count remain zero at R060 close. Any later object-only
investigation must be labeled and preregistered as its own hypothesis, not represented as
passing R060's measured-DRAM admission gate.

## Five directions and next gate

- **Compute:** unchanged C010 BF16 BF16->FP32 accumulation and all routed/shared expert
  work were issued in the diagnostic forwards. No arithmetic was reduced.
- **Memory:** counter permission blocked the proposed observation. Logical tile extents are
  not substituted for measured DRAM traffic or hit rates.
- **Scheduling:** C010 kernels were selected by `GemmGrouped` for the intended launch filter,
  but no successful per-kernel counter record exists. No schedule change was timed.
- **Overlap:** no streams were added. The four sequential calls each synchronized; diagnostic
  event time does not establish overlap or a production benchmark.
- **Communication:** single fixed GPU, no inter-GPU communication. No credentials, external
  model trace or other website optimization trace was used.

R060 is closed without a candidate, native54, memcheck, nine audits or official six-shape
run. Official best remains C010 `peak_fraction=0.0967`, with no C011 or changed official
trajectory. `knowledge_uses=[]`.

# Low-token CUTLASS profiler correction

The raw profiles are `runs/r11/profile-wrapper.json`,
`runs/r11/profile-inner-call.json` and `runs/r11/paired.json`.

For the R11 T=512 path, five forwards in the initial wrapper profile showed the
CUTLASS grouped kernels' total CUDA time of 4321.90 us. The labelled call profile
using profiler-record `CPP_FULL_GROUPED_ROUTING` (three forwards) reported:

- CPU-time aggregate: 8856.435 us for the C++ wrapper label (about 2.95ms per call),
  **including nested host waits and not a standalone sum of all CPU event rows**.
- CUDA time for this labelled scope: 11639.258 us total (about 3.88ms per call,
  **including descendants**, so it is not an exclusive cost).
- The two CUTLASS GEMM device kernels themselves: 4321.452 us total
  (about 1.44ms/call of reported device-kernel time).

Those raw numbers are not interchangeable; explicitly avoid adding the
label-CPU/label-CUDA scopes again as though they were exclusive disjoint time.
R11's authoritative A/B comparison already shows T=512/1000 slower than R7.
T=129 is not one of the advertised benchmark's token sizes, so its 2.79x
development speedup does not prove global ranking improvement.

The benefit of true per-expert M is retained as a research hypothesis, not
promoted as an accepted speedup. R7 remains the best native full six-shape
score with PASS, until a new full result demonstrably replaces it.

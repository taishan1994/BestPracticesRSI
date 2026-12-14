# Cold-L2 T=1 event-boundary diagnosis

Using the frozen `src.eval.timing.time_variant`, with ten warmups and fifteen
trials with a 128 MiB L2 flush before every trial, R7 yielded **0.616032 ms**
(original score had 0.598720 ms in its run). The host-cost label around the
whole small forward showed 70.55 us CPU and 596.53 us CUDA (self-inclusive
nested scopes; these are not independently summed into totals).

Device-kernel measurements in the same event boundary for 15 invocations:

| kernel | fifteen-invocation CUDA us |
| --- | ---: |
| small_gate_up | 263.56 |
| small_weighted_down | 332.65 |

As a check, independent cold-L2 profiling found 0.616224 ms, and small kernels
together about 0.060 ms in profiled aggregates; this is not a reason to subtract
cold samples from warm samples. The verifier's endings were inspected directly,
not inferred from tools.

This invalidates the prior unproven idea that the small path has mostly
host-only idle time. R9's CUDA Graph shows no consistent gain and is not used.
The next optimization opportunity is one of the two actual GEMV/weighted-down
blocks, with their own instruction/mem-parallelism, not an imagined host-gap
optimization. R7 stays the best accepted full-matrix candidate until replaced
via full original scoring and original full numeric checks.

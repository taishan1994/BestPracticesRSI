# R10: exact-M CUTLASS grouped GEMM — correct, but no global gain yet

The candidate includes `candidates/r10/solution.py` and the required adjacent
`candidates/r10/r10_cutlass_grouped.cu`. Those exact files were used to build
`glm52_moe_r10_grouped.so` for sm120 in the frozen NVIDIA image. The test is
a real C++ Grouped GEMM with independent `GemmCoord(count_e,N,K)` for every
expert, not Python/CuTe DSL or `torch._grouped_mm`. The original per-expert
weights stay in exact BF16 and accumulate in FP32.

## Correctness evidence

`runs/r10/diff.log` tested the complete model (not only primitives) at
T=129/512/1000. All three had `bad=0`, `max=0.03125`, and the final line
`DEVELOPMENT DIFFERENTIAL PASS`. The reference file, exact helper tolerances and
production branches are retained. This is screening, not a replacement for the
full original `check.py`. R7's full original PASS is retained separately and is
not inherited by R10 just because their large-branch formula is similar.

`runs/r10/resources.log` records the real sm120 `GemmGrouped` kernel resource
entry: TB16/128/64, 128 registers, 1024 B reported shared memory, zero stack,
and no local memory.

## Actual clock-matched measurements (R7 / R10)

See `runs/r10/paired.json`. Each row had three accepted pairs at SM=2272 MHz,
MEM=12481 MHz on allocated GPU6. All were genuine timed forwards including
routing, GEMMs, SwiGLU, scatter and shared expert.

| Shape | R7 ms | CUTLASS MS | Interpretation |
| --- | ---: | ---: | --- |
| 512 | 10.197344, 9.788448, 9.798464 | 9.978368, 9.962016, 9.968224 | one gain, two regressions; no reliable retained gain |
| 1000 | 9.977248, 9.975936, 9.986368 | 10.157344, 10.168576, 10.156704 | about 1.7–1.9% slower |
| 129 | 26.675425, 26.686272, 26.695456 | 9.433760, 9.435616, 9.429184 | 2.83× faster |

Actual per-expert `count_e` removes most padding, but it also brings dynamic
metadata, CUTLASS device scheduling and a different tile. These are not
mathematically free. One tile config is not a globally superior MoE operator.
R10 must not be promoted as globally higher score based on T=129 alone. R11
tests a distinct 32×128×32 / five-stage tile with the same compact route.

# R061 preregistration: N192 static resource and launch-feasibility audit

## Boundary with R060

R060 is closed with `ERR_NVGPUCTRPERM`, zero selected GPU counter launches and no
measured DRAM bytes. Its H32 DRAM admission was **not** passed. Its N192 prototype remains
uncompiled and unexecuted. This new round does not reinterpret a profile failure as either
a bandwidth result or an admission. It is a separate static-feasibility investigation before
any GPU forward or timed selection.

The exact source is the R060 frozen audit, not a new implementation copied from any trace:
- `n192-moe_fused_silu.cu-v1`: `ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726`.
- `n192-solution.py-v1`: `e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b`.
- The canonical prototype files must match those two byte-for-byte before import.
- The original files and R060 evidence are not to be rewritten to make a later checker pass.

## H33

Does replacing the C010 threadblock and pair-epilogue `GemmShape<128,128,32>` with
`GemmShape<128,192,32>` compile to a launch-feasible SM120 object with zero spills, real
BF16 tensor-op instructions and supported dynamic shared-memory storage? If not, reject it
without spending GPU numeric or timing cycles. If it does, obtain narrowly scoped real GPU
numeric evidence before any timed comparison.

The raw GEMM N dimension is 192. In W1, adjacent gate/up pairs are reduced to 96 logical
hidden columns per raw tile. There are six 64x64 warps, hence 192 threads and a 128-register
accumulator fragment per thread in the host coverage model. No active warp occupancy or
DRAM benefit is inferred from this count. The most recent actual C010 object has 254 regs,
stack/local zero and static shared 1024 B for each grouped GEMM; dynamic shared storage is
a separate template property and must be measured rather than taken from the resource line.

There is no claim that larger logical token coverage reduces physical DRAM traffic. R060
could not test that hypothesis. Likewise, previous N256, M64, warp32 and unroll failures must
not be conflated with this exact N192 object.

## Procedure and ordered gates

1. Re-verify canonical/frozen source identity, parent hashes and unchanged official/reference/
   check/benchmark/timing files. Preserve all existing R060 logs and objects unchanged.
2. Compile a small host-only type-layout probe against local CUTLASS 4.3.5. It will print the
   exact `sizeof(GroupedGemm::BaseKernel::SharedStorage)` for C010 and N192, for both the
   ordinary and pair-reducing W1 kernel union, thread count and accumulator sizes. This
   is compile-time type-layout evidence, not a profiler result. The W2 shared-storage class
   is identical even though its runtime K differs.
3. Compile the **unmodified frozen N192 prototype** in a newly created R061 SM120-only build
   directory. Never use R027 `build-local`, R027 `official-build`, R060 build, or a retained
   multi-architecture directory. Importing the extension for build/resource inspection does
   not count as a forward or a candidate test.
4. Save the original object, `.so`, exact hashes, `cuobjdump` resource output and full SM120
   SASS. Both grouped GEMMs must have threads-per-block 192, no stack/local spills, valid <=255
   registers per thread, full-tensor BF16 HMMA semantics, and shared-storage size supported
   by the selected device's max opt-in dynamic shared-memory attribute. The CPU/GPU property
   query is not an active occupancy measurement. No claim of measured cache or counter traffic.
5. Only if those resource checks pass, build a real GPU unit driver using the unchanged
   reference math and dynamic router. Include `T=[1,2,127,128,129,191,192,193,511,512,1000,
   4096,4127]`, nominal/small/large stress, negative/zero edge values, duplicate routes,
   inactive experts, non-multiples of 128/192 and output/work poison where meaningful. Compare
   every relevant output against the actual reference, preserving per-case tolerances and
   raw exception logs. The T=1 padded 15 rows are not real token work.
6. A later timing gate can only use passing object and numeric gates, intact source identity,
   fixed device, equal warmup, interleaved same-window rounds, actual-clock evidence and all
   samples. No isolated diagnostic forward is an official score. A production candidate must
   still complete native54, memcheck, nine audits and one independent official six-shape run.

Stop at the first failed gate; retain any compiler error, stack/local usage, partial build,
unsupported launch setting, invalid result and all earlier attempts. Don't repeat a failed
candidate just to obtain a better timing window. No N192 numeric or performance claim exists
at preregistration.

## Five directions

- **Compute:** unchanged full BF16 BF16->FP32 MMA, full K, both gate/up BF16 round trips and
  FP32 SiLU*up in the real source. Inspect the actual SASS, not only source intent.
- **Memory:** measure template shared-storage type sizes and launch resource fields. No DRAM,
  cache-hit or occupancy-utilization claims from those values.
- **Scheduling:** N128->N192 raw tile changes six warps vs four while warp/instruction/stages
  and device-only schedule remain unchanged. Measured persistent grid behavior requires a
  later real launch; this round does not assume a CTA/SM advantage.
- **Overlap:** none added; no stream concurrency or speculative replacement computation.
- **Communication:** fixed single GPU UUID masking only, no EP/NVLink or credentials.

Official best remains C010 0.0967. There is still no C011, new official point or candidate.
`knowledge_uses=[]`; no other model/website optimization trace is used. No commit/push.

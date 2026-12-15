# R068 / H40 preregistration: N64 token tile, local admission only

## Evidence and chosen hypothesis

C010 official measurements at fixed shape order are 10.334880, 10.340640, 0.415424,
13.702080, 8.807968 and 8.934176 ms; overall peak_fraction is 0.0967, not the target.
Mid/small shapes dominate the weak geometric mean. Existing C003 changed TB_M 128->64
and C007 changed warp M 64->32, but neither reduced C010's unused token dimension.
N192 increased TB_N and now has broad real hidden-stage discrepancies with no proven root
cause. No existing N64 CUDA implementation was found in this project.

H40 creates a new independent N64 prototype from the actual C010 SHA-pinned source. Exactly
two CUDA type arguments change `GemmShape<128,128,32>` to `GemmShape<128,64,32>` (default
grouped GEMM and PairReducingEpilogue). The warp/instruction shapes, four stages, genuine
257 device groups, packed gate/up layout, LDA=4096, BF16 intermediate rounding, FP32
accumulation/SiLU*up, all routing/gather/combine, eight real routes and shared expert remain
unchanged. This reduces padded token work when all real routes fit one N64 block, but does
not assume it reduces measured time: smaller tiles can reload weights and reduce reuse.
No achieved occupancy, DRAM traffic, cache rate, stall or speed is inferred from tile counts.

## Orderly admission

1. Generate separate source/solution files, retaining official reference/check/benchmark,
   numeric stress, tolerance and shapes at their exact previous hashes. One isolated
   SM120 build; preserve old objects and trajectory.
2. Save source/object/extension digests, CUDA resource dump and SASS. Static compilation is
   not correctness, dynamic opcode counts or a speed result.
3. If static construction succeeds, execute the unchanged local numerical/cache gate:
   T boundaries 1,2,127,128,129,191,192,193,511,512,1000,4096,4127; seeds 42,123,456;
   official nominal/small_hidden/large_hidden contexts; explicit duplicate-route/inactive/
   zero-negative cases; then output independence and weight/address/version/load/_apply/
   workspace switching in the inherited gate. Stop on first error; preserve reached records
   and exception. This is not native54 or official evaluation and contains no timing sample.
4. No sanitizer or timing is admitted in this continuation boundary. If every numerical gate
   succeeds, a later round must separately admit native54, cache audits and required
   memory-safety checks before any explicit same-clock matched timing. No old N192 timing is
   restored, no repeated profiling seeks a favorable window, and no official C011 is claimed
   without an independent unchanged six-shape evaluation.

No external model/site optimization trace, no obsolete prototype modification, no locked
clocks, no evaluator/metric modification, no commit/push. `knowledge_uses=[]`.

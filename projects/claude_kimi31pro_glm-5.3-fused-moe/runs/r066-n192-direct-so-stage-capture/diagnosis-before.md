# R066 / H39 preregistration: minimal direct-SO saved-stage capture

R062/R064 saved a standalone poison workspace not used by Model; R064's actual output nevertheless
had NaNs. R065 correctly passed the caller workspace to N192 and completed synchronization, but
its added metadata extraction ran before length definitions, lost all outputs before saving, and
therefore provides no numerical answer. No timing has been performed in any of these rounds.

H39 isolates the minimum task: load the unchanged frozen N192 SO under its actual extension name;
use a reference Model only as the BF16 weight container under the recorded GPU seed 2026; genuine
`pack_weights`; the same T=1/seed42 inputs; and one direct extension forward with an independently
0xFF-filled workspace. No JIT/import locks, source edits, evaluator modifications or timing.

After full reference/forward synchronization, copy that actual workspace to CPU **before** further
metadata processing and save every required XG [9,4096], hidden [9,2048], down [9,4096], output and
reference BF16 bit file. Then count finite/NaN/Inf and poison, compare nine XG rows bit-exactly,
read the frozen-layout counts/offsets/inverse/row_ptr, and use unmodified nominal `check_correctness`
on the saved result. The CUDA operation executes all eight actual routes and shared expert, all
full dimensions, packed weights and FP32 accumulation. No zero-padding entries become real tokens.

A single N192 forward is admitted. Any error preserves its raw result and partial raw files; the
forward is not repeated within this round. Neither passing one nominal new-weight observation nor
nonfinite findings can resuscitate timing without subsequent candidate admission. A corrected
staging control is not a new candidate, cache-wrapper test, memcheck certificate or native54.
`knowledge_uses=[]`; no external model/site traces, retained-object overwrite, lock removal,
reference/evaluator modification, official evaluation/C011, commit or push.

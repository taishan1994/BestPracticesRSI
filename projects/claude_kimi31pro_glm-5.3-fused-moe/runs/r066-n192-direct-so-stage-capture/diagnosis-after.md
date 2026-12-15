# R066 / H39 closeout: actual bound workspace captured; N192 numerical admission fails

## Observation boundary

The unchanged frozen N192 SO was loaded directly. A reference Model supplied real BF16 weights under
GPU seed 2026; `pack_weights`, one full reference and one direct N192 forward with caller-owned
workspace all ran on the fixed UUID. Synchronization completed before the workspace, candidate output
and reference were copied to CPU and their raw BF16 bits saved. The launcher exit 0 and its roughly
5-second whole-process interval mean only instrumentation completion, never a CUDA timing or score.

All prior poison-stage explanations from R062/R064 remain bounded by their unbound workspace; they
are not combined with this observation. R065 provides no numerical stage because its host exception
preceded saving. This round, in contrast, actually saved the workspace passed to the extension.

## Actual GPU observation

Input is the official nominal T=1, seed42 case, with eight unique real routes and the shared expert.
The eight chosen experts each have count one and the routed prefix ends at eight. All nine gathered
XG rows equal the true token bit-for-bit, with 36864/36864 finite XG values and no 0xFFFF poison.
XG and the reference output are bitwise identical to the R063 C010 control for this input/weight set.

The actual first GEMM pair-reduced hidden stage has 18314 finite values, **58 NaNs and 60 Infs**
(out of 18432), and no original 0xFFFF poison. Down has 36864 NaNs and zero finite values; output has
4096 NaNs and no finite output. Some down NaNs happen to have raw bits 0xFFFF, which is not memory
safety or non-execution evidence. The unchanged official nominal checker returned **false:
`solution contains NaN`**. This is one real numerical observation, not a formal full correctness run.

## CPU-only follow-up and correction

`analyze_stages_cpu_v1.py` compared the already-saved bits without another CUDA forward. The v1
Python helper had three post-observation host issues, corrected without changing raw evidence:
a filename used `-` rather than `_`; one call passed `run=` where the helper accepts positional
`path`; and its W2 filename/block slicing initially also needed correction. Its finally saved v1
report must not be confused with those earlier failed helper attempts. Its per-row FP32 means can be
infinity from accumulation overflow, so they were not meaningful physical summaries.

`refine_stage_comparison_cpu_v2.py` preserved v1 and used FP64 CPU deltas. It gives a genuine finite
max W1 magnitude of 3.2831931495887422e38 and 247 finite values above 1e30, distributed over every
row. There are 16310 finite values with magnitude <= 12.5, the R063 control's maximum magnitude;
most finite W1 values are therefore not extreme. Only ten of 18432 corresponding W1 BF16 bit fields
are equal between N192 and C010, but C010 must **not** be treated as a bit-exact first-stage oracle:
changes in legal accumulation ordering can change low bits. Extreme/nonfinite locations appear in
all sixteen 128-column blocks rather than one clean tail block. This establishes broad sparse
contamination in first-stage results, not one specific write predicate, fragment or warp root cause.

The full source diff against C010 is the two tile declarations N128 -> N192 (grouped Gemm and pair
Epilogue) plus the pybind description string, with the same packed-weight LDA=4096. CUTLASS code read
while studying the iterator shows its default output layout is RowMajor, its `store` advances
one Fragment at a time through the custom ThreadMap, and `store_with_byte_offset` obeys row/column
predicates. Reading this is not a dynamic proof of mis-mapping. The present data do not distinguish
fragment indexing, iterator addresses, changed mainloop behavior, compiler/resource effects, or
another N192-dependent defect. No invalid access, profiler counter, bandwidth, stalls or achieved
occupancy is claimed.

## Decision and next boundary

The frozen N192 object remains rejected as a production candidate. Numeric admission is non-negotiable;
there were zero timing samples, zero formal correctness records, no native54, numeric-stress suite,
candidate memcheck, nine audits, C011 or official evaluation in R066. No timing of a repaired variant
is admitted until a new independently sourced object passes the required gates, under matched clocks,
warmups and AB/BA repeats. No modification of the frozen source/object, reference, checker, tolerance,
stress cases, official timing protocol, other model trace, commit or push occurred.

Official trajectory remains C001=0.0908, C004=0.0939, C008=0.0953, C010=0.0967, SHA256
`e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`.
`knowledge_uses=[]`: CUTLASS source reading is documented here but not registered as a project
knowledge-card use or external model optimization trace.

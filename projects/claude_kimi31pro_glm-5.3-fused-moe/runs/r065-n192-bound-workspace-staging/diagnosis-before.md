# R065 / H38 preregistration: actually bound N192 workspace, one forward

R064 established a host observation error: its detached 0xFF workspace was not assigned to the
Model's `_workspaces`, so `sol(*inputs)` allocated a separate internal workspace. R062's all-poison
intermediates and its R064 copies therefore were not the actual forward's intermediates. The
saved final model output still had 2752 NaNs; no numeric or memory root cause is established.
R063 explicitly bound its workspace to the C010 extension, which preserved its control validity.

H38 asks only what the retained N192 extension's **actually passed workspace** contains under
exactly the same T=1/seed42 input, GPU-weight seed 2026 and initialization order as R062/R063.
Use the hash-pinned R061 CUBIN/SO and unmodified wrapper for parameter creation/packing, but call
`._ext.forward(*inputs, *packed, workspace)` with the caller's explicitly allocated poison buffer.
Do not assign a diagnostic CUDA keystroke to a reference computation or skip a real route.

No CUDA/CUTLASS/Python/reference/checker/production change is authorized. The extension performs
all route counts, prefix/gather, two grouped GEMMs and nine real rows including shared, full K/M/N
and full expert weights. No cudaMemset replacement of outputs except the original counts zeroing.
The one forward is without sanitizer and without timing, followed by full reference and sync.

Save XG [9,4096], W1 hidden [9,2048], W2 down [9,4096], output/reference [1,4096] BF16 bits and
finite/NaN/Inf counts. Reshape XG to [9,4096] before exact per-row comparison with the real token.
Read counts, prefix offsets, inverse and post-gather row pointers using the existing layout. Keep
raw metadata. Call unchanged nominal `check_correctness`. If CUDA throws before this, preserve
traceback/partial files and never substitute a clean checker result.

Only one direct N192 forward is admitted. A reference-matched output under this new weight sample
does not erase R061's failure, establish native54 or promote a candidate. A NaN/finite stage result
must be interpreted using the real workspace and metadata, not the R062 unbound poison buffers.
No repeated runs, memcheck promotion conclusion, timing, official evaluation or C011 in this round.
A subsequent source repair or memory-instrumented run needs a new hypothesis/object directory.
`knowledge_uses=[]`; no other model/site traces, evaluator modifications, retained-object overwrite,
lock deletion, commit or push. The official trajectory remains unchanged unless an independent
six-shape evaluation legitimately produces a new point, which this diagnostic cannot do.

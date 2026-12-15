# SiLU 8-value vector read/pack eligibility

C51 was rejected: windowed batched call cardinality alone did not improve geometry.

This isolated experiment builds C50 unchanged plus a row-based BF16 activation
SiLU kernel. Each thread loads eight `gate/up` bf16 values through two uint4
loads, applies exactly old-scalar `a/(1+expf(-a))*u` and converts each pair with
`__float22bfloat162_rn(float2{...})`, promises exactly one write per logical
output. `gate` address is `[row*2I, column]`, `up` is `[row*2I + I, column]`.
Actual main `nroutes` and shared token counts determine row launch, not erroneous
`nroutes*I` blocks. C50`s shared `C50Shared` object lives through the join exactly as before.

All six T>1 first calls against frozen C50 must be bitwise identical, not just tolerance.
screen every T512/1000/2048/4096/4127/8192. A concentrated T=512 with 4096 selected routing
pairs passing through the same expert is also compared bitwise. Perf is still not inferred
if unmeasured. The native copy with SiLU scalars removal should be cheap only after
valid base output; any mismatches fail immediately during compare and stop timing.
No user-visible `check.py` pollution or native binary evaluated as successful until then.

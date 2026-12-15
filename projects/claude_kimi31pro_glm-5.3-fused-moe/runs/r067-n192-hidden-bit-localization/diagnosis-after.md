# R067 closeout: retained-bit residue analysis narrows interpretation, not root cause

No new CUDA context or forward was created. The analyzer verified R066's manifest hashes and
its totals (18314 finite, 58 NaN, 60 Inf, 247 extreme finite), then grouped the existing bits by
hidden-channel residues and M128 regions. The R066 manifest was not rewritten.

No compact residue explanation emerged. Nonfinite/extreme events occur in every modulo-8,
modulo-16 and M128/half64 partition; only one modulo-64 class has no NaN/Inf/extreme event.
Among the 16310 finite values whose magnitude does not exceed the C010 control maximum 12.5,
16300 have different BF16 bits from C010. Their FP64 median absolute difference is 1.041015625,
90th percentile 5.230859375, maximum 18.125. This rejects describing the differences as merely
low-bit rounding: values remain broadly numerically different even before considering nonfinite
values. Still, C010 is not a per-cell W1 correctness oracle, and these statistics do not distinguish
accumulation, fragment addresses, mainloop, compiler behavior or another N192-dependent cause.

A command's small result-printing helper indexed `r['modulo_8']` rather than
`r['residues']['modulo_8']`; its KeyError came **after** the successful analyzer wrote its complete
JSON/log. The successful retained output was then read and summarized directly. No CUDA failure or
new forward is represented by that host-display error. There is zero timing, zero new correctness,
no candidate and no official score.

The frozen N192 stays rejected without an isolated mechanism. The next structurally different
experiment will be an independent N64 source/object and local numerical admission, not another
N192 forward or a timing run. This does not assume N64 correct or faster. No DRAM/stall/cache/
achieved occupancy is derived from logical work. Official trajectory and all previous source/object
bytes remain unchanged; no other model trace, commit or push. `knowledge_uses=[]`.

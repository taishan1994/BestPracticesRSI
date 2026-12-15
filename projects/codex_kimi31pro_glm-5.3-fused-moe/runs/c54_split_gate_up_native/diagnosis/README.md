# C54 half-width diagnostic and rejection

No official source or checker is changed by this directory. The first full-MoE
screen failed with `max_abs=2.59375` and `1,013,561` out-of-tolerance values,
as preserved in `../compare-before-copy-failure.log`.

This follow-up tests the isolated two-group W1 intermediate, not a full-MoE
replacement. Separate single N=2048 GEMMs in `../normal-moe-row-screen.log` have
small BF16-level deviations. In contrast, the C54 two-group split produces
multi-value or non-finite differences in `../w1-two-group.log` and
`../w1-two-group-synchronous.log`. Consequently ordinary BF16 reduction-order
rounding alone cannot justify those outputs. A per-child sync also did not make
all experiments correct. The original workload's numeric tolerance is relevant;
ordinary reordering does not need bitwise equality, but these large errors are
not ordinary reordering.

`nsys` captured eleven `cutlass_80_tensorop...grouped_128x64` launches in the
isolated width probe (`../n-width-kernels.csv`); this by itself neither selects
a fast SM120 candidate nor diagnoses library corruption. In particular there
remain self-written pointer-array and descriptor lifetimes to audit before any
blame is assigned to cuBLAS. `../expected-fp32.log` is a draft with observed
non-finite random oracles as well, so it is not an acceptable reference proof.
`minimal_w1_probe.py` only exposes the tested parent/candidate intermediates.

## Decision

Reject C54 for now. No timing was awarded to a numerically incorrect candidate,
and no score greater than C50's 0.0897 was generated. A future resurrection must
first isolate and fix the multi-group N=2048 intermediate error, compare at the
official operation's tolerance on original inputs, and then pass the original
54 case checker and original six-shape benchmark. Do not substitute these
microprobes for those gates, and do not conclude the GPU lacks native BF16.

The `n-width` profiling input preparation is not inside timed events and is not
reported as MoE runtime. Clock locking is not available. The UUID selects
physical GPU5; never replace it with bare `CUDA_VISIBLE_DEVICES=5`.

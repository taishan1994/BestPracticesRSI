# R071 host-check clarification before first timing

The original preregistration said that `compare_moe.py` verifies SM120/188 SM identity as well
as the physical UUID. Inspection of `compare_moe.py:112-121` shows that it explicitly checks
one masked CUDA device and the UUID; it reads device properties but does not assert major,
minor or SM count. The fixed environment's `TORCH_CUDA_ARCH_LIST=12.0` is not a physical-device
identity check.

Before the first v2 import/timing run, `direct_so_compare_stage_v1.py` therefore adds explicit
guards that the sole CUDA device is major=12, minor=0, multi_processor_count=188 and the fixed
UUID without the `GPU-` prefix. It saves these observed properties after a successful run. The
original comparison is still called unmodified. This corrects the host-boundary description;
it does not change any timing rule, shape, warmup, sample, clock bracket or admission decision.

The original diagnosis file remains unchanged as preregistered evidence and is bound by hash.
This correction is additional evidence, not a claim that a missing check in the original tool
was already present. No GPU forward or timing failed and is being retried: R071 v1 stopped on
the pre-existing C010 JIT lock before importing torch.

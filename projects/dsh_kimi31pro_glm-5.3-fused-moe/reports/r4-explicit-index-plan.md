# R3 原 check 与 R4 显式索引分支

## Formal result

Original frozen `check.py` was launched against R3 with source sha256
`605ec4a8c89417a828e44649097fdbb6fd1ea52024488ff1d074722d11beda26`.
Its first language gate reported:
`cuda_language: ok framework=cuda_raw evidence=global_kernel`.

In the initial shape's actual candidate forward, conversion of the complete
selected expert table to float before BMM tried to allocate another 39.62 GiB
after 57.72 GiB existing use; original check stopped on `torch.OutOfMemoryError`.
This is a **resource failure, not a valid numerical FAIL/PASS**, and disqualifies
R3 as an efficient release candidate. No total score exists.

## First usable lesson for the big redesign

- Do not promote complete expert weight tables from BF16 to FP32 within every
  forward just to hide a numerical problem.
- BF16 two-stage grouped GEMM and FP32 reduction/merge can stay within the task
  memory budget. SwiGLU precision can be measured independently if needed.
- A loop-by-expert explicit reference output can be close while the actual
  CUDA-block forward is not; one simplified pack probe is not enough evidence.

## R4 simplification

R4 uses explicit `source_flat` torch indexing to pack and scatter, paired
`valid` masks on padding, FP32 `index_add_` reduction, and standard BF16 grouped
BMM plus an authored CUDA BF16 SwiGLU. Its responsibilities are to establish a
correct baseline and diagnostic reference, not to claim final speed.
All output paths compute the full routed and shared experts, with no output memoization.

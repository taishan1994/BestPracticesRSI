# R0 diagnostic baseline: not yet passed as baseline

## Exact task path

`Model.forward(q,k,v)` → K-block mean → per-query block score/top-8 → two-word selected-block → per-(head,query) online sparse softmax (ascending key order) → bf16 output. Official grading retains the public `reference.py`, not this candidate, as the numerical oracle.

No other-agent solution/result/trace was read. There has been no benchmarking of this candidate yet, so no false "first baseline score" or speedup is attributed.

## Hardware + environment evidence (project task-specific)

- On 2026-12-11 03:27Z, GPU7 UUID `GPU-41827f44-8b72-f5f4-5750-84337c9fcb73`, 188 SM / 97,887 MiB. `nvcr.io/nvidia/pytorch:26.03-py3`, PyTorch 2.11.0a0 / CUDA 13.2, own BF16 smoke succeeded.
- Sustained single-GPU second-job-free tests: 512 MiB D2D copy about 1462 GB/s (read-write sum); 4096^3 BF16 GEMM about 400 TFLOP/s; 8192^3 BF16 GEMM 403.4 TFLOP/s in a complete run; H2D 52–55.5 GB/s and D2H 57.3 GB/s. Load makes PCIe return to Gen5 from idle Gen1.
- Before every formal scorer, physical GPU7 foreign-compute-PID isolation is required. Container ordinal 0 is only mapped GPU7; do not confuse container inventory with host physics. 100% idle SM with 0 MiB cannot by itself block this authorized device when processes/timing say free.
- The acceptance helper assumed utilization <=5% at each repeat. This can become ambiguous even without foreign jobs once PyTorch activity and sampling overlap. Its copy of the failed repeat is not silently marked as a success. Mode-specific host-UUID isolation and workload ownership identity are needed.

## Numerical failures already observed and exact fixes attempted

1. Own initial warp multi-key tiling mixed each lane's D-fragment dot reduction with lane-local selection flags and had a partially written output. All shapes must be rejected; candidate did not become an optimization baseline.
2. Correct simple representation: one warp per query, each lane owns `D/32` dimensions for every key. Full q·k dot via warp sum, broadcast its common scalar before same-shared online softmax. Fixed-LANES output stores `D/32` values directly. Small cases `(1,1,65,64)` max abs zero/few ulp, `(1,2,129,64)` max abs 0.0009765625, `(2,2,257,128)` <=0.0009765625 in an earlier flag-layout version passed the nominal tolerance.
3. At `(1,2,511,64)` the earlier version and `Mask2` successor both produce illegal memory accesses. This is unresolved until actual memcheck reports the invalid instruction/address. The progress of the first 3 cases does not imply the long-context orientation is correct.
4. Static review: 1 word cannot encode 128 needed blocks. `Mask2={lo,hi}` for every (B,H,S) fixes shift>=64 uniformly; no approximate fallback.
5. Spec text wrongly changed the reference tie-break into smaller indices. Correct is `(importance,block-index).sort(reverse=True)`, tie favors high index. Production comparison should use `(score[b]>score[best[z]]) || (score[b]==score[best[z]] && b>best[z])`; exact equality without epsilon addition. Same FP32 reduction order is not promised by algebraic `mean K` simplification, need all actual check cases.
6. q/k/v should all be CUDA-contiguous-bf16 and same device; kernel args use explicit float/uchar/ulonglong pointers, not bf16 metadata streams.

## Five-direction initial reading

- Scheduling: 3 CUDA kernels + allocations within the timed forward. No per-query host loops. Correctness comes first; profiling has not yet completed, so no % budget in optimization claim.
- Computation: dense-equivalent FLOPs is only a scoring denominator; actual block scoring `B*H*S^2*D` is reduced only to full-block representative algebra (algebraically not exact FP32 accumulation order). Raw selected attention ~576 keys per late query.
- Memory: direct long K/V gather selected indices; input pointer layout is contiguous `(B,H,S,D)`. Dense (SxS) flags were replaced by two uint64 rows. No approximate sparsity/new shape shortcuts.
- Overlap: not used; eventual warp/MMA K/V batching is hypothesis only until byte/instruction counters show benefit. Estimated perf cannot elect a candidate.
- Communication: not applicable single GPU, no network, no cross-GPU use. PCIe inventory describes initialization/outside measurement; all six shapes fit device.

## Current blocker and next evidence

`(1,2,511,64)` illegal access, traced with `compute-sanitizer` in isolated process per shape. Keep valid small-shape behavior, then run original check at six cases, including nom/small scales. If acceptance has missing iterations, return to hardware before claiming any formal performance number; do not call this a project blocker due to hardware availability because CUDA has worked and device is free.

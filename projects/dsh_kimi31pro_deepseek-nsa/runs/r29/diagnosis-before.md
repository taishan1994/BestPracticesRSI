# R29 pre-measurement diagnosis

## Scope and source identity
R29 is the exact R23 source (`e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31`) except the two scalar inner-attention expressions read the same BF16 K/V element at lane `r*32+l` through `__ldg(kp+r*32+l)` and `__ldg(vp+r*32+l)` before the unchanged float conversion. Candidate SHA256 is `7edda9ee01216cc42436301302db6de528b70c8bc36cf1b789ee17604c878774`. Parent bytes and all selection, causal, complete-D, and independent per-query softmax/state logic remain unchanged.

## Five-way pre-test assessment
- Bottleneck evidence: R23's own established native original-six measurements remain the timing reference. No new R29 timing exists at this point.
- Scheduling/computation: unchanged physical map and full-D reduction. `__ldg` cannot reduce arithmetic or provide approximation; on sm_120 ordinary const loads may already compile into the same read-only path.
- Memory: hypothesis is whether the explicit non-coherent scalar BF16 K/V instructions materially change address/load code or consolidation on RTX PRO 6000. No blended/packed vector addressing is introduced.
- Communication/overlap: not applicable; no cross-query data transfer, asynchronous communication, or new overlap mechanism is added.
- Expected falsifier: small-reference failure or no repeatable lower six-shape geomean versus adjacent R23 measurements under comparable independently observed SM frequencies.

## Protocol
Compile/run the original `tools/smoke_candidate.py` with isolated `NSA_BUILD_DIR=/workspace/runs/r29/build` on physical GPU7. If correct, fetch tested remote bytes to `runs/r29/frozen/solution.py` and benchmark with the original `tools/score_candidate.sh` sequentially: R29-first, R29-repeat, R23-parent-first, R29-child, R23-parent-again. Preserve each run's raw output, SHA, process return code and independent clock trace. No clock modification or concurrent job is permitted.

## Current unknowns
Compilation and small-reference results, raw six medians, clocks, benefit, and (if eligible) canonical existence are pending. No promotion or canonical/full-shape claim is made here.

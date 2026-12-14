# DeepSeek NSA operator contract

Status: public protocol frozen on 2026-12-11. Own R0 has all-original-check PASS and two A/A performance runs (3.409357/3.432128ms) on GPU7. Optimization target is strictly <0.072ms geomean with same frozen scorer and comparable clock trace. New query-tiled paths are research only until proven.

## Semantics and source restriction

- q, k, v and output are contiguous CUDA bf16 tensors of `(B,H,S,D)`; only graded contiguous fresh inputs are in scope. D=64 or 128, batch/head/sequence per the frozen matrix.
- For every `(b,h,t)`, split key positions into 64-key blocks. The score of a key `(j<=t)` is `q_t dot k_j / sqrt(D)` in fp32 reference arithmetic. A partial block's importance is its mean over [block start, min(block end,t)]. Future blocks have no eligible importance.
- Select the first 8 when `(importance,index)` is sorted descending as in `block_imp.sort(reverse=True)`; equal importances therefore prefer the **larger** index. Union selected causal key indices with `[max(0,t-63),t]`, ascending. Self/local window always exists; no `(-importance,-index)` inversion may remain in implementations.
- Exact fp32 softmax over that selected set, V-weighted sum and bf16 output. There are no learnable weights, no persistent state, no output caching and no opportunity to reuse prior invocation results.
- Reference is the public Python `reference.nsa_attend`, NOT the performance kernel. `Model` must have a load_state_dict-compatible `_dummy` bf16 buffer and calls no forbidden attention primitive.
- Do not read, copy or adapt any published leaderboard solution, audit annotation, archived run or trace. All kernel choices must be justified from the problem and own measurements.

## Graded matrix

| id | B | H | S | D | coverage |
| --- | ---: | ---: | ---: | ---: | --- |
| s0 | 1 | 16 | 2048 | 64 | aligned long |
| s1 | 1 | 16 | 4127 | 64 | final partial block, odd S |
| s2 | 1 | 8 | 8192 | 64 | longer context, fewer heads |
| s3 | 1 | 8 | 8191 | 128 | D=128, long and partial |
| s4 | 4 | 8 | 1024 | 64 | batch short sequences |
| s5 | 2 | 8 | 3000 | 64 | odd mid-length |

`check.py`: seed 42 at all six shapes, cases `nominal` and `small_qkv` after excluding `large_qkv`. Nominal uses bf16 atol=0.1 and rtol=0.1. `small_qkv` uses atol=0.0005 and rtol=0.05. Original CUDA-language and forbidden-library scans and strict `state_dict` loading must pass. Supplemented with independent target-kernel comparison at all six cases, new buffers/pointer-in-place modifications, scale 8.0 (non-gating exploratory stress), and consecutive differing invocations.

`benchmark.py`: uses seed 2026 inputs per shape. Each timed invocation has 10 warmups, a 128MiB device write L2 eviction, synchronization, and one CUDA-event interval. Median of 15 invocations for each shape, independently initialized between shapes. Input-allocation and compile time are outside scored windows. `peak_fraction` is a geomean of `(4BHS^2D / ms / 500TFLOPs)` using dense-equivalent FLOPs, not the physical sparse-work utilization. The publication rule is millisecond geomean plus speedup relative to the frozen published anchor.

## Target and decision

- Public top value at 2026-12-11: **0.072 ms**, lower better; target: locally frozen score strictly below **0.072 ms**, with at least three independent fresh end-to-end candidate scorings in an isolated sequential process on physical GPU7. Store each shape's samples and median, not just the geomean.
- First locally correct candidate = internal baseline, not an official leaderboard submission. No comparison against another model's unpublished local execution.
- Any candidate failing correctness or CUDA gate is not promotable regardless of timing. Tail blocks, top-8 order, D=128, B>1, local-window behavior and partial invalid blocks are mandatory.
- Compile/prepacking is warmup, not scored. Outputs must be produced from current input values every invocation; no stale graph/pointer/data identity shortcuts. In-place input overwrite (scale/value changes) and fresh tensors at different addresses must give appropriate valid output. For capture/replay audit, compare consecutive replay after mutating actual q,k,v buffers.
- First ranked candidate must be compared against parent on the same random inputs using alternating process order A/B/B/A, GPU clocks samples and at least three candidate medians. If checks reveal device frequency variation, record it and avoid claiming a frequency-normalized result.

## Environment and boundaries

- Revision `abdcfe5932140a10da8cb27795000e34f6734425`; public problem/scoring files SHA256 manifests.
- Physical GPU7 `GPU-41827f44-8b72-f5f4-5750-84337c9fcb73`; SM120, 188 SMs, 97,887 MiB, 2430MHz maximum SM, 600W cap, PCIe5x16.
- Container `nvcr.io/nvidia/pytorch:26.03-py3`, PyTorch 2.11.0a0 / CUDA 13.2. Build archived with solution SHA256 and flags.
- Do not stop foreign jobs, change clocks/power/ECC/root settings or use other GPUs. Before/after every timed run inventory index→UUID, compute PIDs, clocks/power/throttle reasons. GPU7 has reported 100% utilization with zero memory/processes while CUDA smoke ran; treat compute PIDs plus actual timing/clocks as decisive, not that single idle-util number.
- NCCL, NVLink and cross-node networking are not on the critical path of this single-GPU kernel; report them as not applicable for this task. HBM bandwidth and dense BF16 tensor throughput are required project acceptance probes.

## Bottleneck and optimization rules

Measure per phase useful FLOPs/bytes, kernel launch/serialization overhead, V/K gather locality, top-8 selection and shared-memory/register cost before broad rewriting. Selection materialization, representative-block algebra and multi-stage reductions are legal only if they preserve exact selected index behavior (or remain inside the original correctness tolerance without changing the spec selection contract).

Allowed: custom C++ CUDA extension along with operator scaffolding needed for correctness. Not allowed: hiding work outside the timed `Model.forward`, performing q/k/v-dependent preprocessing at model construction, replacing the task with cached outputs, sparse approximations that change selected attention keys, or changing scoring files.

Per candidate archive under `candidates/<id>/manifest.json`: parent id, code SHA256, source, CUDA/PyTorch versions and SHA of loaded boot files, build flags, check/profiler/benchmark paths, correctness results and decision. Under `runs/<id>/`: command, raw logs, GPU samples, SHA256 of timing path, per-shape latencies and median/geomean calculation, measurement limitations and decision.

References: the repository's [KDA methodology](../../../knowledge/methodologies/kda-kernel-design-agents.md), [AKO methodology](../../../knowledge/methodologies/ako-agentic-kernel-optimization.md), [external-operator reproduction](../../../knowledge/methodologies/external-kernel-score-reproduction.md) are methodology only; no unchecked external performance result enters the local denominator.

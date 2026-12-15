# GLM-5.3 Fused MoE candidate ledger close (2026-12-13)

## Headline evidence

- The formal entry point is `benchmarks/problems-rtxpro6000/01_glm52_fused_moe/solution.py`; it loads `glm52_c40_official` from the exact C40 source `glm52_cublas_grouped.cu`.
- That source and `runs/c40_decode_vector/official_source_snapshot.cu` both hash `b658cb1b5cbec46c9a6b6d8c4faa204f1406529a842b8b8779e9239925cd1256`.
- Independent evidence: ✅ original-shape correctness PASS (6 shapes × seeds 42/123/456 × nominal/small_hidden/large_hidden) under the original `check.py` logic, and ✅ six-shape original `benchmark.py` peak fraction **0.0890**, Benchmark_EXIT=0. Real protocol is GPU5 seed=2026, 10 warmups, 15 events and 128MiB L2 flush.
- **Required >0.1440 remains unmet. Do not mark the optimization objective complete.**
- Confirmed official lineage: C08 0.0611 -> C14 0.0655 -> C15 0.0694 -> C17 0.0743 -> C18 0.0837 -> C40 0.0890. Candidate identifiers describe attempts, not 43 valid promotions.

## Latest fixes and measurements

| T | C18 ms | C40 ms |
|---:|---:|---:|
| 4096 | 11.578144 | 11.482528 |
| 4127 | 11.488096 | 11.502496 |
| 1 | 0.556992 | 0.379328 |
| 8192 | 17.871361 | 18.287169 |
| 512 | 9.111808 | 9.098848 |
| 1000 | 9.457472 | 9.465376 |

- C39 repaired the WMMA short-row write boundary, K last-block/work sharing and 64-bit pointer strides but compiled micro path could not exceed cuBLAS.
- C40 expands only T=1 downwork from old per-slot serial launches to 512x9 CTAs with 8warps for actual rows, all eight top routed slots and one shared expert, FP32 reduction. All other shapes inherit the working C18 cuBLAS grouped calls. Printed score gain ratio vs C18 ≈1.0633, T1 latency ratio 1.4684. Some non-T1 deltas are noisy, not per-shape wins.
- C41's incomplete local cuBLASLt grouped micro probe never achieved valid output; do not infer a general platform prohibition or a performance result.
- C42 first draft had bad initial-call external-stream behavior, was superseded by parent-controlled implementation with real disjoint expert splits. Parent control had correct tested outputs but no worthwhile/stated-winner routine; reject.
- C43 raw weight tile direct WMMA small matrix gained speed but full active-expert integration has major regressions. Real five-shape screens bitwise equal to C18 controls. T8192 is **17.712352 ms (control) vs 147.981476 ms (C43)**. Reject without original formal checker/benchmark or trajectory insertion.

## Budget / stopping and time

C01..C43 were opened, exceeding the project-provided accounting value `max_candidates=40`. Continue only observability, preservation, and reporting; do not open C44 under the current candidate ledger. This is a local ledger stop, not a claim the task impossible or that its target is reached. Preserve historical IDs, failure logs and the explicit boundary between failed experiments and admissible evidence.

NVML and `nvidia-smi` lock commands give NoPermission on assigned physical GPU5. Current workloads are on the exact GPU UUID (masked `/dev/nvidia2`) with the original seed and event protocol, but strict equal-frequency comparisons could not be made. No claim that SM=2415MHz was locked.

The logged wall interval must not be presented as exact measured GPU-hour spend. The goal_instr budget demands exact audit outside this checkpoint; optimization elapsed includes idle waits and diagnostics. Parent/root-level user permission checks are a separate task from the kernel. Repository `/home/redacted1/p6000/BestPracticesRSI` is mode 0777.

## Replication snapshots

- `runs/c40_decode_vector/official_source_snapshot.cu`
- `runs/c40_decode_vector/official_solution.py` (alternate filename: `official-solution.py`)
- `runs/c40_decode_vector/output/check.log` final PASS and progress line tracing
- `runs/c40_decode_vector/output/benchmark.log` complete raw six-shape event measurements and `peak_fraction:0.0890`
- `observability/iterations/c40-decode-parallel-official.json` and chart groups
- `observability/iterations/{c39-small-expert-wmma,c41-lt-grouped-unsupported,c42-disjoint-group-streams,c43-shared-tile-moe-rejected}.json`
- `runs/common/clocks-capability.log`

udget-provenance: Local project task.yaml has max_candidates 40 and 12h, but original/current upstream prompt has Take as long as you need. `C01-C43` was a local experiment ledger, not an official evaluator ceiling. This note supersedes any headline insisting official user extension is required. See budget-provenance/FINDINGS.md.

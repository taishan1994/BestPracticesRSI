# R31 numerical diagnosis (own raw CUDA on physical GPU7 only)

Input parent for this attempt was R23 e1bb01b...; R31 K-row exact starting SHA was 65598241d84a53... . The original R23 canonical PASS does not transfer to either new source.

## Directly observed failed original R31 S1 (ordinary float* debug)
- Candidate score before gating = 0 although reference 64D dot was -4.202600479125977.
- original selected/local union bit 1 and firstKey 0; q0 local includes only token0.
- P0=1, valid row den=1, other side den=0; even dim zero, odd dim NaN.

The first canonical R23/hash was intact and no score was attributed to R31.
Working QK and small PV primitive execution demonstrated BF16 WMMA support; this was not a hardware unsupported issue.

Located conclusion semantics:
- Warp-wide materialization must be union across all real rows shared mask, not each lane's private choice.
- A query branch selects all actual keys in its own selectedBit blocks but local-only current tail start max(b64,t-63), with causal j<=query. Overlap handled by one block enumeration and valid key per query.
- One lane per qr fills all 64 prob slots (including zero padding). Do not let `row=lane>>1` predicate bypass q8..15.
- Explicit current blockMax/blockDenom needed for each row, both alternating V-D owners have their own previous m,den,acc updates from shared current block statistics.

# A/B timing protocol
Original public score_candidate.sh used with source recorded and no modification benchmark/reference/checker. Physical GPU7 only, no clock changes. Original benchmark performs 10 warmup, 15 CUDA event median samples each of six original shapes with 128MiB L2 flush; raw per-shape values and clock/power/temp CSV are retained.

Before valid timings, some broken orchestration calls imported leftover runs/solution.py because benchmark's own `REPO_ROOT=parents[2]` points to runs. That accidental own diagnostic file was moved to runs/r31debug/shadow-solution.py. Invalid prior base invocations are never included in timing or canonical evidence. Valid completed original run IDs are r31parenttimed1 -> r31fullunionchild -> r31parentfinalrepeat, each process_exit=0.

No canonical entry was substituted into public solution; public original SHA remains verified at finish. No canonical check ran on this not-promoted implementation.

# Lifelong target status
Full-union candidate runs correctly but has far more physical materialization and measured 3.942778ms, not near 0.072ms. It remains experiment/r31-row-corrected, not promoted. R23 is retained as parent trajectory. Objective remains unmet.

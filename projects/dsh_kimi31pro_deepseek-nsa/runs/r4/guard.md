# Active R4 diagnostic states

Original R0 SHA182fba58 is the frozen correct baseline, re-verified twice with
source and clock traces. Do not overwrite sha source or rewrite final logs.

R4 currently separately built around 2026-12-11T05:29 UTC. No proof of its
correctness yet. Remote compile errors earlier (`m.def_ nsa`, static shared
configuration, accidental literal markdown lines) retained only as development
failures; they are not evidence of GPU instability.

While running public differential, GPU7 memory789MiB,sm2422MHz,utilization100%
with own Python candidate. No other approved GPU used. This is not a clock
controlled formal timing, so no absolute speed inferred from it.

Possible outcomes:
- If COMPUTE invalid, log source sha and physical IDs; memcheck in isolation.
- If numeric mismatch, stop long raw check until boundary wrong is rootcaused.
- If development differential passes all tail/D64/128, run original check with
  frozen candidate id, then run exact official timing with source+clock similarly.
- If slower than R0 baseline for every shape, record not promoted, don't push.

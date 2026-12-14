# Independent static review and targeted audit — R0

Source: only this project's own solution.py and public `reference.py`. No other model solution, annotation, run archive or trace was consulted.

## Findings and resolution

1. Fixed intermediate mean-address associativity:
   `off / D * nb * D` parsed left-to-right as `off * nb`. Change to
   `((head * nb) * D)`; actual address is exclusively head/block/dim. Probe at
   S=511 was invalid in pick_kernel; after explicit offset fix, same four small
   reference comparisons passed. Previous candidates failing memcheck are not
   valid baselines and their timing values are not salvageable.
2. Two uint64 are necessary for 128 blocks at S=8192. Allocating one would
   produce UB shifts by >=64. Candidate uses Mask2{B,H,S,2} with hi naming.
3. Tie order is `reverse=True` `(importance,index)`, equal score favors larger
   index. The first version's strict `b increasing` insertion was wrong; the
   condition now includes exact-equality `b>old`. No epsilon fudge.
4. q,k,v all use device-contiguity-shape-dtype validation and typed data pointers.
5. Warp consolidation correctness initially failed because a D-fragment dot
   was reduced only to lane 0 and then combined with other lanes' own selected
   bits, plus partially uninitialized output. Baseline now uses a warp row and
   dot-broadcast per ascending selected key, each lane maintains D/32 V
   dimensions and identical softmax scalars. It passes finite reference deltas
   over small cases but must still cover entire graded matrix.
6. FP32 mean-K changes floating accumulation order; it must be checked on
   actual graded inputs and not called bit-equivalent. A rejection if a
   physically different selected block changes output beyond specified bf16
   tolerance is mandatory. No exact selected-index promise beyond the spec's
   accumulation.
7. Current selection serial ascending-insertion per query leaves a potential
   optimization target: top-8 warp metadata, representative algebra, true causality
   tail. Any candidate must be compared against fixed correct R0 before more
   work-avoidance.

## Timing/policy boundaries

- Timing has not yet been accepted from R0. Original full check is current;
  `check.py PASS` status, per-output max absence error, all D and unusual S
  remain required. No speedup percentage is recorded until that succeeds.
- Before official scoring: physical GPU7 UUID, zero foreign compute pid, read-only
  clocks observed at short interval and beginning/end. Frequency cannot be
  assumed from max SM or persistence mode. All candidates must use same device
  clock setup (none altered), original warmup/L2 flush/trial sequence and same
  upstream source hashes.
- Original correctness gate deliberately excludes large_qkv. Scale 8 and ptr
  mutation are additional audit, not a replacement for nominal+small gates.
- No official leaderboard submission is being made; "beat public 0.072ms" will
  only mean local same scorer consistently better until leaderboard maintainers
  provide audited submission and official sequential isolated regrade.

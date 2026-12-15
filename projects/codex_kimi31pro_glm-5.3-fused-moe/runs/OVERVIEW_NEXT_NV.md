C15 has a complete original six-shape, three-seed numeric PASS and full original score 0.0694, exceeding earlier C14 0.0655 and C08 0.0611.
C18 has completed both official gates and achieved current best 0.0837, with T8192 17.871ms and T4096 11.578ms. This remains below required 0.1440; continue C21 wide-warp and blend/replace downstream stages rather than close.
The applied tile32 experiment is a regression at smaller T. Tile128 differs by N:
 T2048: 11.76ms->10.13ms; T4096:19.61ms->12.81ms;
 T512/1024 approximately unchanged.
Static per-problem routing rows must support both tile128 and tile64 without dropping work. Original CTA version must be preserved unless revalidation wins on all official shapes and intended correctness goals.
Frequency runs observed (not locked by user permission) dynamic clocks on GPU5; itemize timestamps and event reason if any. Do not promote unpaired frequencies as paired.

## Resumption correction

C18 is the official best at 0.0837; C15 and C17 are historical. C21 has a complete official score 0.0741, not a pending gate, and does not replace C18. The 0.429664→0.374528ms T1 result from C40 is screening evidence only, not a new headline or official six-shape score. The mixed binary has also passed an independent FP32 per-expert oracle for ordinary and duplicate-expert T1 routes with max_abs_diff 0.0187547 and 0.0195737, respectively; its measured native times are 0.376672 and 0.139520ms. Full six-shape original gates remain necessary. The target remains >0.1440. See runs/FREQ_AND_PROGRESS.md for C39 failure and clock limits.


C40 is now the best official candidate at 0.0890, with full matrix PASS. C18 and C40 parent snapshots retain the fallbacks. T1 from 0.556992→0.379328ms; continue routing bandwidth/big shapes instead of decode-only scope. Strict target >0.1440 not met, clocks unlocked.

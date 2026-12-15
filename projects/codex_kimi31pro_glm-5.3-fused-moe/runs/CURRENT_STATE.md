# Current formal optimization state after C61

Formal best is **C61 peak_fraction=0.0904**, original 54-case checker **PASS**,
and unchanged original `benchmark.py` printed **`RESULT: OK`**.
The original raw metric uses six exact event-latency medians with original
FLOPs/500 gives `0.09043572412329984`; fyi old exact C50 is0.08979095461035391.
Do not substitute values from rounded TFLOPS printout, such as0.0905766.
Geomean step latency's measured improvement over C50 is1.008196x,
not generic hardware-specific uplift: T4127/T1/T1000 have small regressions.
T8192 official timing C50 17.840864ms to C61 16.956127ms (~4.96%).

C61 retains C50 shared-expert side stream and C40 T1 decoder. It partitions
real dense expert output N into 256-column chunks only if that particular
nonempty expert has >=192 routed rows. Smaller-row experts retain fullN.
Every original route/K, all BF16 operations and weighted FP32 reduction still
execute, withB=column*K andC=column,fullC leading dimension, original T/N.
NoN/M grid, N/T layout reinterpreted, precision reduction or dropping experts.
Dynamiccomponent-managed per launch and buffer lifetimes preserved.
The actual source/official binary SHA are:
`abecf37fdcda4a7630cf3acfe84cf52328b814509b295dd14fdb1a1551ae9cbf`
`88c81986aa3cc9ed81393db94525374ad91edafa1ff3cf678fe6ea63fe9d9f39`.

Evidence is `runs/c61_adaptive_n256/official/check.log` and benchmark.log.
Backup C50 source was stored in `official/native_parent_before_c61.cu`.
Target **strictly >0.1440** remains NOT met. Continue improvement forT1 and
other limited batches; C56/C57 etc are not scores/regardless header not reach.

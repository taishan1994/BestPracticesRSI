# R45: Distribute exact D64 Qdup replication over 32 lanes

## Exact parent, immutable constraints

**R44 `97e7ed92004f` / full Python 97e7ed92004ef411bd848627e9361225836cf147facfdfb89387000cd32fe718**, original full-shape `cuda_wmma/global_kernel,wmma` canonical PASS with public old original source hash restored (182fba58). A new child must **not inherit** this as proof. All new source files must **check each genuinely selected physical individual key**: its own full q·K product on **every** embedding dimension terminates before the present private query softmax max, denominator and separate V‑dim normalized accumulations update. Dim D128 remains complete, not folded as half‑dimension key scores or mixed V‑D/normalizer coalescing. Chosen top8 expected original dependency `(importance,block_index)`, false tie branch must not select arbitrary blocks. Partial true causal tail means/counts and `selected∪last64` overlap exactly once remain any order.

## Hypothesis: exact same shared matrix B content; just better warp fill scheduling

For D64 only, R44 has a loop `for(part=0;part<D;part+=16)` and condition `col=lane;col<16;col+=32`. Inside it, 16 repeated Q columns are copied (`part*16+col*16+dim` <- current q `[part+dim]`) but only 0–15 lanes are active. The duplicate‑query B fragment columns deliberately replicate one **private actual current query**, not other queries—not mix keys/D pieces. Its actual all‑D tensor rows then apply original private per‑V‑D state after whole rawdot whose each real physical K's D fragments all complete.

R45 now loops `jc=lane;jc<D;jc+=32`, with `part=(jc>>4)*16` and `col=jc&15`. CfD64 (64), first iteration lc0–31 maps part0 or16, second iteration32–47 map32 or48. Each of these lanes still writes all 16 dimensions ×the correct global‑col. `part+col=jc` for the chosen definition, yielding exact identical addresses and **bit-identical BF16 input content** as R44. So all desired sixteen columns, all D fragments, all data remain; only active‑lane scheduling differs. There is no approximation or emission of half-dsto partial-score. Original full QMMA loop remains for all32 bits? No, all 4-D16 chunks for D64, and full-D packed scalar computation for D128 per entity. C row i represents *that actual selected physical key* and every QMMA chunk is accumulated **before** normalization, no incomplete‑D subgroup‑scalar, other key D portion, or group global Smax/denom used for independent output-V_D normalization.

Full causal block only `if constexpr(D==64) if(selected && end-first==64)` enters fast branch. `selected` must be genuine original bit, not union material with merely coherent window. No future K or V at j>t is read before its norm update. Tail/local‑only blocks, partial end conditions and D128 as before use each real j's raw full‑D scalar then **independently update** output‑V_D multiplications for that **same** selected key; no mixed partial‑D norm hacks.

## Current phase: significant but small measured whole‑native gain only; new canonical underway

As‑scored source `6d4e1a9f90c66dbfd3e3134ff3fcce3657ef3d5b7c83a533868a29d0440c7d13`, compiled and passed original five reference cases **before** benchmarking: `S1/S65/S127` zero max error, `D128S129` error 0.001953125, S513 0.000244140625, all zero invalid at the original tolerance, terminal R4_SMOKE_PASS. This is necessary numerical evidence that correct copy scheduling is not changing the per‑physical‑key/D‑Dimensional score association, not a speed or canonical claim.

In serial parent‑child‑parent actual original complete‑six shape iteration (seed2026, ten warmups,15 event timed trials median per shape,128MiB L2 flush before every timed forward):
```
R44 parent first = 1.300085663896379 ms
R45 balanced     = 1.296199132792083 ms
R44 parent last  = 1.3002470345513795 ms
```
Arithmetic mean parent control geos=1.300166349223879 ms; measured ratio=1.0030606535149045, about **0.30513% lower total median geometry**. Small not a world‑record claim; shapes 0,1,2,3,4,5 must not drop out of the geometry. `peak_fraction` is not the concerning result and doesn't replace computation. High‑clock selected NVML SM medians=2317/2317/2325MHz for parent‑first/child/parent‑last; raw observations no modifications and not宣称every invocation constant。 Never claim any clock actual tuning fixed boost baseline normalized latency. `source.sha` in scored batches confirms 97e7... parent and6d4e child. Independent sampler raw power retained; no other entrusted GPUs, process interference, or other model traces.

## Current diagnosis before next after-proof

**Computing / scheduling.** Main attention D64 primitive per private physical selection still requires **complete D qK before each V-D same key** normal‑weighted update. Q replication used current tensor B with one local private Q repeated columnwise. This patch reduces known half‑warp idle initialization rather than fabricating speed by deleting required D. No promise of order‑of‑magnitude improvement from this micro-optimization alone.

**Memory.** The references consumed the original block memory layout `(part*16+col*16+dim)`. New scheduling preserves that **literal** shared data layout and all shapes/time inputs. LocalQdup originally width 16 copy cols has1-4more chunk*16 rows for depthD, but alldata raw same only warp distribution changed. BF16 exact value fields used directly, no output altering float conversion introduced.

**Communication.** Existing one‑warp-per-current-query pattern keeps neccesary `__syncwarp` before matrix fragment consumption and between score group reads/reuses. No score/tail broadcasts, no modified collective mask, no new cross‑thread denominator or merge-part‑D sorry copied normal state. Same returns logic and event L2 flush `runPyDoc` unaffected.

**Numerical quality.** Real public small ref zero invalid across D64, D128, true partial tails. No precision shortcut or scaled approximations, no changed benchmark tolerance. Public `reference.py` stays unchanged. Generated `.source.sha` dims and actual `Model.__init__` hidden Qdims exactly original wrapped pipeline. Source ID full six include one‑byte‑changed patch not alias trusted only by directory name.

**Resource / occupancy audit from actual R44 child .so (`31f133a...`) matches descriptor semantics:** `attend<D64>` **77 registers**, **4096 B shared**, `attend<D128>` **51 registers**, **0 B shared**; **both stack0/local0**. These counter‑specific facts, not presumed best schedule, do not prove faster because SASS may generate extra arithmetic for balanced indexes. Should have actual matched complete‑six event evidence and original all shape correctness before promoting. Resource audit only explains why lane fill scheduling is plausible without spilling; no claim of huge speedup by removing **no existing** spill traffic.

**Outstanding must finish:** true original `check.py` at actual public original problem root with **this exact candidate** installed after checking before byte identity and valid old public source SHA backup. Terminal check PASS plus process_exit0 and restored public digest are separately required. Until that finishes, R45 is **not promoted**; R44 remains legitimate parent. Even if validated, strict **external first <0.072ms whole-six native geo** remains far below current 1.296ms local window and remains unfinished; continue optimizing do not mark overall goal complete.

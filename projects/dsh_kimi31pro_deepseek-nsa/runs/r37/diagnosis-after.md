# R37 paired BF16 direct-field native packed loads: validated native win and canonical PASS

## Legitimate parent

R34 den-first, SHA 70874ae13975a9520a10ae01f9f51422fe06adc96d6e42dcccfceca2c5f9a4c6.
Its own original all-shape `check.py` PASS exists before this candidate normalization change. No canonical state is inferred through it; R37 has a separate full canonical proof.

## Correct tested source

`kernels/deepseek_nsa/candidates/r37-bfloat2-native/solution.py`, exact sha256
`cb88a729dad4eafa4d9cb07fbb21e89791c903d6a70a30da28566e8082ae48fb`.
Parent chosen selected/local-last64 top8 pathway is retained completely. Only q/k/v access gets correct direct aligned paired BF16 handling:
- R = D/64 per physical row, adjacent QC).x/y are each converted to FP32 individually.
- D64 uses one contiguous bf162-pair per lane spanning physical 64 channels; D128 has 2 such pairs across lower/upper aggregate 64D for one physical key, never chopped off dimension  sizes.
- Each selected physical key receives complete qK from its actual current query qv and that same key's raw K across all dimensions using original balanced XOR warp reduction *before* online-softmax score update.
- Local/selected top8 union, overlap de-dup per concrete physical key, causal tail mean/real actual valid key counts (min b*64+64, t+1) and future exclusion are unchanged.
- m and denominator private for one independent query; acc[2r] and acc[2r+1] stay normalized per distinct output V-dim using this exact key exp factor, not cross-output channel nor mixed-logits denominators.
- K/V pointers still increment by D only after complete physical j full-D score and normalized V accumulation. This doesn't admit using parts of another key to fake current full D.
Correctness does not come from approximatively joining D chunks belonging to other q or mixed output V channels. It comes from genuine necessary computations expressed as paired host-contiguous loads; original full-D final normalization per output stays intact.

## Original narrow smoke evidence

Exact compiled/uploaded cb88a source passes *original public* reference comparisons S1,D64; S65,D64; S127,D64; S129,D128; S513,D64, each **zero invalid**, ending `R4_SMOKE_PASS`.
Candidate S65 corrected to error0 vs prior interpreter helper variant's incorrect fake vector path; earlier bad custom float2 helpers are NOT included in this canonical branch. D128 maxerr is 0.001953125 at original permissive tolerance (still reference-compatible), S513 maxerr 0.000244140625. These limited inputs prove necessary numerical compatibility and selected-key+corner handling but *not full canonical*.
The parent backup-bytes after running remain byte exact; no parent scoring canonical data is substituted for this child.

## Native full six-shape median geometry (unchanged protocol)

Physical **GPU7 RTX PRO 6000 SM120 only**, default power clock policy. Original `benchmark.py` SHA 7d1b3d5a... with seed 2026, 10 warmups, 15 CUDA-event timed trials **per fixed six shape**, median per shape and each timed call cold L2 vet128MiB of flush. Full-forward combined routines, not selective phase peak.

| run | six public median values,ms | CPU full-six geo,ms |
|---|---|---:|
| R34 parent first | 0.871328 1.847232 2.105376 3.282176 0.703456 1.294976 | 1.4710097484161064 |
| R37 matching bytes | 0.799712 1.701312 1.944672 3.202368 0.637824 1.186368 | **1.3629897072339499** |
| R34 parent closing | 0.869792 1.851136 2.097696 3.273952 0.703680 1.297760 | 1.470188532420145 |

Control arithmetic mean of two parent geoms: **1.4705991404181256 ms**. Relative to that,
R37 **1.07895102407087x** speed-up, **7.317387194553904%** lower geo latency. All six medians actually decrease vs first parent, not only selector or phase cherry-pick; shape3 approx 3.273 vs 3.202128 dim candidate, shape4 .7037 -> .637824. Full routine local seven percent improvement but **external strict point 0.072 ms remains nowhere achieved**. No internal single-shape extends finest window beyond this physical source, and any apparent claim previous R34 full shape values are different before parents (older ~1.38ms): compare native adjacent clocks on current window with clock data, not mean ratios between radically separate system exposures.

Raw actual SM/Power/temp records exist per run. The high-clock (>=2200 observed) selected stats:
parentfirst 'sm median 2321 MHz (2302–2325), selected count34, power median122.19 W;
child sm median2317 (2310–2325), power median123.32 W, selected count31;
parentlast sm median2317 (2280–2325), power median120.22 W, count33.
These aren't locked 2422MHz or every timed trial constant. Time bound context provided without pretending no boost ramp. All original raw .csv files stay anchored to actual run directories to prevent rewording selected medians as clock policy changes.

## Actual all-shape canonical on exact cb88a

After preserving R34 as separate evidence, full original `check.py` ran from real `/workspace/upstream/kernelbench/benchmarks/cuda/problems-rtxpro6000/02_deepseek_nsa`. SHA group checked *cb88a...* in candidate `scorer/solution.py` and in _temporarily substituted public solution_. Real stdout:
`cuda_language: ok framework=cuda_raw evidence=global_kernel`
`PASS`
`process_exit=0`.
Original language report is saved `cuda_language.json`; framework=cuda_raw, cuda_evidence=[global_kernel], forbidden_hits=[], ok=true. This is concrete **full original canonical correctness of R37's own new source**, not five-case validation, not `RESULT: OK` from scorer.

The prior several wrapper mistakes did not actually execute full check (bad locations/lyric typo) and are not called canonical FAIL either. This one genuinely ran finished using explicit path-root checks, not copy `check.py` into dummy nested root that would mis-route parents[2]/src.eval. Old public original was preserved in ccheck/public-original.py; afterwards **public-restored.sha equals 182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f**, confirmed by a second live hash query. So legitimate non-permanent evidence-covered public source is restored and same new cb88a source frozen under runs/r37/frozen. No false inherited PASS or shims.

## Why this branch is useful vs failed vector shortcut experiments

R35 four-row subgroup scheduling was publicly correct but globally slower (1.58716ms vs1.46991 control); R36 explicit fast exponential emits exactly same SASS as expf under fast-math flags and got negligible change; earlier packed attempts max-error>2.6 at S65 show why software vision alone is not sufficient. Correct source R37 instead halves scalar BF16 q/k/v loads (verified by the local reviewer on this form) while keeping every required full-D score, group mask/‾causals and case assignment ownership verbatim. Actual original all six shapes benefit around 7.32% and complete canonical validates same new source. It thus becomes legitimate next parent; future more advanced optimizations must still be native measured and their own full canonical validated.

## Remaining work

Do not equip this 1.363ms result with artifact leaderboard claims. **Strict native geometric loss over the public original six must still eventually become <0.072ms (external first); this is not accomplished.** Next candidate after R37 must pass the complete public-smoke smoke chain, original matching-source time comparisons (parents first/after), and same-hash full canonical (original problem root plus public restore). Do not lift shared/LSE partial dimension mixing, future-token causal breach, or partial D normalization changes for benchmark gain. Current R37 legal parent hashed cb88a729..., native measurements and all-shape logs are supplies for continued development.

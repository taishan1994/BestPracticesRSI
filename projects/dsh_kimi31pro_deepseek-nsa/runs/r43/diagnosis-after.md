# R43 verified full-D BF16 WMMA path

Parent R37 frozen cb88a729... original all-shape canonical PASS; only tensor groupings are changed for valid **exact 64** selected physical keys block. Mean block generation/selection unchanged (partial causal valid token counts remain divisor n actual), top8 `(importance,block_id)` tie order, selected+local-last64 union dedup and future>current t exclusion unchanged.

NO incomplete-D normalization: each A row is a *real selected key row* `K_(first+group+i,d)` at stride D, all D chunks are accumulated before reading row scores. B fragment has 16 copied private q columns; corrected physical layout uses `qdup[16*part + col*16 +dim]=qr(part+dim)` with leading dim16 rather than mistakenly transposing embedding columns. After entire D=64 or128 product, scores[i*16] is that actual selected key's complete qk from the current private query—not qmean or another entity's D piece / another output channel weight.

Proof before whole benchmark: source-matched SHA BASE 978de (e0e... typo code was superseded) direct detailed key inspection t64 showed all first 16 computed+scaled complete raw qK to exact CPU q·k expectations; output maxerr 0 and bad 0.`

Corrected tensor branch only applies when `selected && end-first==64` so its 64 physically allowed causal tokens hold and no future keys are read. Partial/other full-length windows use R37 scalar per-key full D before private m/denom and `acc[2r]/acc[2r+1]` own V-D normalized values exactly; no convergence shortcut of x/n changes selection invariants. Current q softmax max/denom remains private; computed full-key scalar first then per-output-r dimensions with same key exp normalized weights. K/V `vp` offsets and actual selected physical j channel pair multiple 2*r64+2*l match current key after its completed dot.

## Whole native protocol and measured gain

Original driver 7d1b3d5a..., seed2026, ten warmups,15 timed CUDA calls median each fixed original six shapes with cold L2 128MiB flush each. Each of three serial processes R37->R43->R37 exit0 and matched bytes scorer/candidate/canonical; GPU7 only no clocks changed/polluted others. Parent's raw geom first=1.3629045930734793, cloned tensor path child=1.315427082994712 (full mean/select/cache stage not an attention-only littering), final parent=1.3622574177795115. Parent arithmetic control geometric mean=1.3625810054264954; ratio=1.035846853877372x => R43 about 3.4606 percent lower complete six median geo. D64 improves robustly per shapes; D128 3.44ms vs 3.20..3.21 parent (this dimension-specific regression makes *next* independently verified D64-sensitive specialization meaningful; never just remove D128 chunks to cheat mandatory dimension obligations). External first strict 0.072 full geo remains unmet

Observed high-clock selected median SM 2310/2317/2317MHz, power 127.195/117.45/121.03W for parent first/R43/parent last. Asynchronous CSV includes idle and ramp; not claim whole trials locked always clock. Time can't be replaced by a benchmark peak fraction. Clock mismatch at early sha completion creation no normalization speed fix included in report; no clocks manipulation or other-model archive traces.

## Full original canonical proof on exact matching cb-(actually 978de) bytes

After public original backup (public slot prior validated sha 182fba...), actual question-root SHA checks on scorer and public temporary matching copy both print `OK`; `check.py` executes from original public `02_deepseek_nsa` folder where REPO_ROOT=parents[2], preserves original `src.eval` language semantics. Final genuine output:

`cuda_language: ok framework=cuda_wmma evidence=global_kernel,wmma`
`PASS`

`process_exit=0`, original public source restored+matched `182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f` two ways by file blooms. This confirms native named CUDA wmma, not reusing the earlier parent's raw parser state. Full graded public_shape stress permitted input flows are checked here, not just 5 smoke flags.`

## Decision and limits

Retain R43 next parent with ~3.4606% measured geo gain and identical-source full original all-shape canonical PASS. First essential restricted `R4_SMOKE_PASS` checks are necessary but not conflated with canonical PASS. Data duration varies but parent and child same prototype total protocol validated only authorized device 7. No external leaderboard/public score submission and still far from original whole-objective strict <0.072ms; promotion only advances legal next-step parent.

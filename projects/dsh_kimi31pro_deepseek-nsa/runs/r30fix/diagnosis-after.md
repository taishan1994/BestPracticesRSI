# R30fix actual outcome — no numerical pass, no timing

## Identity and exact execution
Final retained candidate: `kernels/deepseek_nsa/candidates/r30-q16-mma/solution.py`.
SHA256 **`19b8513e5b70235c8caa62369ad0c3495ae52ba87f0a2b358cdba35b41384b2e`**; remote mount's smoke log prints that same hash.
R23 parent `e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31` remains unchanged and confirmed parent. Original public solution verified unchanged at `182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f` after experiments, with no replacement.

On physical GPU7 only, original `tools/smoke_candidate.py "$SRC"` and root export `PYTHONPATH=/workspace/upstream/kernelbench/benchmarks/cuda` (see `smoke.sh`) raised at the finite assertion before any `SMOKE` output:
`AssertionError: (1, 64, False)`; process_exit=1. This is S1 D64 non-finite output, not a max-error violation, timeout or performance issue. It applies to input bytes SHA `6d165a...` and final bytes `19b851...`. Original smoke stops at S1; therefore S65,127,513 D64 and S129 D128 were **not run** in final smoke. No `R4_SMOKE_PASS` exists.

## Final actual changes, including real limitations
1. Corrected the obvious original `[embedding][localToken]` K-B base from `kT+kn*16*16` to `kT+kn*16`, but this is **not** a full repair. Original `dc*16` chunk write followed by 256-element steps for kn is wrong; final reduced scratch to 16x64 and fills four independent B panels per D chunk. For each `dc`/`kn`, 32 lanes fill 16x16 `d=i/16,kk=i%16`, `localKey=kn*16+kk`: `kT[d*64+localKey] = k[off+(b*64+localKey)*D + dc*16+d]`, or zero padded. There is immediate full-warp publication then `load_matrix_sync(kb,kT+kn*16,64)`. The next panel overwrites its complete portion, so no other dc/kn scratch is exposed as B. This addresses panel-address problems, not a candidate-incorrectness verdict.
2. Kept `qTile[q*D+d]` row-major A, and QK C score `[query][localToken]` stride64 across all D16 chunks, adding full-warp barrier after four D chunk panels. Shared Q/masks publication was already present. No R23 top8 selector logic was changed.
3. Exposed PV staging bug: old `vT[d*64+kk]` where `kk=kt*16+i%16` is overwritten by each kt piece, and all kt B loads used `vT`, wrong operands. `vT[d*64+kk]` with B `vT+kt*16`, ldm64 preserves the four chunks, exactly one multiplication for every actual same-token P/V component. Output remains row/query, column/outputD `blockAcc[row*D+d]`; no V-channel merging. Denominator/gating unchanged.
4. Removed a wrongly double-added kt fill during proof, as the semantics themselves require. Preserved isolated probe's correct fill— candidate final `d=i/16,kk=kt*16+i%16`, fill `vT[d*64+kk]`, B=`vT+kt*16` is actually tried but full network still invalid.

### Independent minimal PV proof passed, bounds explicitly
Probe `wmma_pv_probe.py`, log `pv-probe-corrected-fill.log`, used `[q][token]` P rowA and `[token][Vchannel]` B col, ldm64, P+kt*16 and `vT[d*64+kk]`, B+kt*16. Eight single-key one-hot P cases passed D64,D128, row0,1,2,3, token0,1,17,63. maxerr=0 and bad=0; other V tokens nonzero. This tests exact PV primitive only, not score/softmax or candidate. Earlier double-indexed `pv-probe.log` failed as expected and is not hidden.

### Probe cautions / not claimed as provider bug
One initial identity probe used `cf.x[0]` for all C outputs, causing mistaken suspicion of provider limitation. Correct FP32 `store_matrix_sync` produces `FLAT_I_KT max 0.0 bad 0` in flat-identity-float-output.log. SASS shows `HMMA.16816.F32.BF16`. Header factory supports BF16 col major B for m16n16k16. The instruction exists but **this does not make candidate layout valid**. Global/staged probes gave different results under address-space choices. As no self-contained diagnostic established a concrete provider workaround while preserving semantics, no unsupported substitution was made.
Discarded transposedQ/A-rowK sources `ec86...` and `419bf...` are not final; `419bf...` still S1 nonfinite. Earlier source `a53f...` still S1 nonfinite. These are evidence of unsuccessful attempts, not intermediates for freezing or measuring.

## Stage evidence vs actual close
`debug-s1.log` on an earlier corrected K/PV base showed QK score=0 vs independently accumulated same q·k=60.933048, p0=1 bd=1, Pacc0=0, block acc output [0,nan,0,nan]. This isolates a prior QK mis-score and proves p==1 is not proof of V weighting. It is not misrepresented as final-byte trace; final must be diagnosed directly from exact S1 final original output/copy. Detailed individual fragment reads need their own correct FP32 store/barrier separate copy before claiming exact provider root-cause. NaN/Inf cannot be downgraded to merely slower numeric precision. All invalid outputs fail future timing permissibility.

## Costs and five directions
- Computation: possible reduction of scalar work was expected, but no legal timing measured it; 0 timing claims.
- Schedule: Q16 tile grouping unchanged; duplicate union enumeration not prove all query access.
- Memory: added staging to fill each valid 16x16 slice which increases storage/loads but is required correct memory behavior; no MFU/MBU estimate.
- Communication: unconditional warp sync across shared write/MMA readers added for correctness, no cross-row shortcuts.
- Quality: correct full-D and V physical-channel equivalence remain unproven beyond component probe; no scoring/performance/canonical allowed.

## Not done (explicit)
- No smoke five-case PASS. No frozen validation candidate or R30 `runs/r30fix/frozen/solution.py`.
- No actual parent/R30/parent benchmark and no clocks/telemetry from scoring. All medians, geomeans, relative speedups, power and frequency are null. Never assume clock fix.
- No original canonical `check.py` run: not a canonical-failed run, just not run for invalid source. No trajectory/promotion update. External <0.072ms goal ongoing, R23 still the confirmed parent.
- `tests/test_evaluation_identity.py` actually ran as pytest from repository root: **5 passed in 0.14s** in `cpu-guard-tests.log`. This confirms guards only. Prior wrong directory/unittest attempts cannot be counted.
- `harness-events.md` details no-GPU authentication/redirect/typing mistakes; not colored as kernel regressions.

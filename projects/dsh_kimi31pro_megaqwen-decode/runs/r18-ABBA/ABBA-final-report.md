# R14 ↔ R18 physical-GPU5 original A/B/B/A and source/state audit

**Completed, in-run only. No official leaderboard submission/rank, no stable-winner claim, and no >4000 overall-score claim.**

## Original correctness and immutable inputs

Both candidates' current **original** `python -u check.py` completed with raw `PASS`, `CHECK_PYTHON_RC=0`, and final schema `cuda_raw`, including `ok=true` and CUDA evidence.

| Candidate | `solution.py` SHA-256 | `naive_kernels.cu` SHA-256 |
|---|---|---|
| R14 | `7a7d96694db0346740526f4e5553a72dc989933074c1b0fc4c0638e877e93343` | `40c6fe2cb0777abe8b0b3b731650b3192a34d1415e1b225f2da32c0510c4e8e1` |
| R18 | `8e54959f7364d24cacf899236f2bd21b0b7b80fc919d1e8e1710a3b87a5c74d7` | `08003b846cc969bc54faeccba48dd9c798a6d55ee75cf668b7aceac492c5799d` |

Original fixture hashes were verified before/source-copy and at runtime: `check.py=52b77f84a377e2ddcf814d195b6b56ab3f38a3783c248fe044e1ae562e19c206`, `benchmark.py=77273f9d565c0122c9aab40572c17c8ab02fc257ba2e77c29db862799fec65a0`, `shapes.py=ff099771097fadd9ecfc70a3b18d2eae5f601dde00b67c71839210895789b346`, `reference.py=9ff6e2fd7c52f06f06eca469f36c4345ebb6844905c5b242c94b51658dc3e04b`, `problem.yaml=bcc469e661dff9d16d85a4470a86b431f9cbdedc9eab281530bdfa497d64692e`.

Hardware: **physical GPU5**, RTX PRO 6000 Blackwell Server Edition, UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`; NGC `26.03-py3`, Torch `2.11.0a0+...nv26.03`, CUDA `13.2`; `sm_120a`. CPU allocation `32-63`, `cpuset-mems=1`, IPC host. Container CUDA0 maps to physical GPU5, checked by actual UUID. No root clock-locking/power manipulation. Source, fixture, extension-cache and unique container staging were used; no other GPU or model outputs/runs/history were consulted.

- [R14 original check log](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__attempt7__evidence__check-r14.log)
- [R14 original check return code](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__attempt7__results__check-r14.rc)
- [R18 original check log](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__check-r18-v2.log)
- [R18 original check return code](completed-evidence-v2/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__results__check-r18-v2.rc)

## Full original benchmark: A/B/B/A

Every sequence used the untouched original `benchmark.py`, all four shapes and **5 trials per shape**: `(2048,64), (8192,64), (32768,32), (131072,16)`. Raw stage return codes A1/B1/B2/A2 were all 0; each raw log contains `BENCHMARK_PYTHON_RC=0`. The source/decoder is never credited with a reference computation as an input substitute. The original scorer computes its own eager floor only in the original fixture code.

| Ordered stage | Candidate | C2048/D64 | C8192/D64 | C32768/D32 | C131072/D16 | Direct geo tok/s | Direct geo / 50000 |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | R14 | 4287.661 | 2309.436 | 1692.368 | 547.366 | 1740.302518 | 0.0348060504 |
| B1 | R18 | 4468.332 | 2307.141 | 1685.742 | 553.822 | 1761.348202 | 0.0352269640 |
| B2 | R18 | 4278.574 | 2295.643 | 1694.992 | 554.161 | 1742.816859 | 0.0348563372 |
| A2 | R14 | 4285.134 | 2300.673 | 1686.276 | 548.197 | 1737.485361 | 0.0347497072 |

Geo is the geometric mean of the original four tok/s outputs, not selection of a best trial, a best shape, or a higher-precision reconstruction from an already rounded aggregate fraction. Original printed aggregate fractions are respectively `0.0348`, `0.0352`, `0.0349`, `0.0347`.

Two-run paired summary:
- per-stage **geometric-mean tok/s geometric mean**: R14 `1738.893369`, R18 `1752.058030`.
- **+0.7571% by this stage-level ratio**, and `0.0347778788` versus `0.0350416506` mean scoring fractions.
- **Not enough to declare a stable winner**: B1/B2 themselves differ at the shortest context (4468.332 vs 4278.574), and A1/A2 show smaller order/thermal variation. No formal rank or >4000 attainment follows.

Raw four-shape logs and derived values, together with return codes:
- [A1 raw](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a1.log), [A1 JSON](pair-extraction-final/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a1.parsed.json)
- [B1 raw](completed-evidence-v3/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b1.log), [B1 JSON](pair-extraction-final/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b1.parsed.json)
- [B2 raw](completed-evidence-v4/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b2.log), [B2 JSON](pair-extraction-final/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b2.parsed.json)
- [A2 raw](completed-evidence-v5/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a2.log), [A2 JSON](pair-extraction-final/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a2.parsed.json)
- Return codes: [A1=0](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__results__a1.rc), [B1=0](completed-evidence-v3/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__results__b1.rc), [B2=0](completed-evidence-v4/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__results__b2.rc), [A2=0](completed-evidence-v5/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__results__a2.rc).

## Actual exclusive-driver/compute ownership and clock/power evidence

The entire four-sequence performance loop was held by driver PID `3329324` on the specified sole flock. Each launch first returned a zero same-UUID compute-PID set. Compute children during the four sequences are recorded below; host Docker runc/init PID is not necessarily the CUDA process inside the container, so a difference is not treated without proof as a foreign owner. The original owner raw logs retain CID, runc/init PID, the actual NVIDIA compute PID and per-second memory.

| Stage | init PID recorded by Docker inspect | NVIDIA compute PID(s) | Peak monitor MiB | SM MHz min–max / median W | Power W min–max / median |
|---|---:|---|---:|---|---|
| A1 | 3329493 | 3330072 | 7046 | 172–2430 / **2422 MHz** | 34.87–402.25 / **378.57 W** |
| B1 | 3369054 | 3369611 | 7046 | 180–2430 / **2422 MHz** | 40.25–406.52 / **381.09 W** |
| B2 | 3422247 | 3422826 | 7046 | 180–2430 / **2422 MHz** | 42.33–405.68 / **380.19 W** |
| A2 | 3474907 | 3475487 | 7046 | 180–2430 / **2422 MHz** | 57.99–402.61 / **377.98 W** |

These are **full-stage 1-second monitor** windows including initialization/prefill/idle transitions, not locked-score-only or same-frequency assertions. No clocks were locked.

- Owner: [A1](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a1-owners.tsv), [B1](completed-evidence-v3/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b1-owners.tsv), [B2](completed-evidence-v4/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__b2-owners.tsv), [A2](completed-evidence-v5/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__a2-owners.tsv).
- [GPU5 clock/power raw CSV](completed-evidence-v5/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__clock-power.csv).

## Source math difference

For the selected exact sources, equality outside the `gqa_shared_merge` function body and its corresponding dynamic shared-memory launch argument was verified, including no QKV/attention/stat-generation/cache/entry-fusion change. Each split relative scale **`expf(m - global_m)` is preserved** instead of an omitted shifted-max correction:

- R14: each feature thread scans all split maxima and computes per-split m/l/numerator scaling. This repeats denominator work.
- R18: first warp reduces `global_m`, computes `scale`, `contribution=l*scale` and denominator with warp operations. Shared array `merge_scale[s]` retains each split's max-exponent; all 128 feature threads accumulate each partial numerator using that same scale. A barrier precedes use of the updated denominator and shared scales.
- The kernel launch uses `gqa_shared_merge<<<16,128,128*sizeof(float),stream>>>` versus R14 zero additional dynamic shared memory. This is storage for up to 128 split scale factors; it does not delete the numerator/m/l correction.
- Python source differs only by unique extension names; actual aliases compiled are separately evidenced for R14 and R18, not a stale-object claim.

[Exact source diff](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__source-diff-naive_kernels.cu.txt) and [source/math assertions](completed-evidence-v1/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__evidence__math-audit.json).

## Final private native source/state audit: PASS

The final private audit used exact frozen own candidates, native BF16 state_dict (`strict=True`) and physical GPU5, **one model variant per CUDA process**, without running/importing a reference forward. The real native wrapper is intercepted only to record/forward its original C++ step and capture live incoming tensors. No synthetic replacement checker is used.

For selected **native** positions, the test records actual `h/K/V/noise` before the raw call and its actual afterwards; it then calls **the same raw C++ step** on cloned buffers of that real before state, not on some top-level or last-time stale response. Each variant's direct replay must be **bitwise equal to its original native call**. Between candidates, differences are evaluated against original absolute tolerance **0.08** instead of a claimed identical rounding order.

Results:
- Both full native worker completions: **R14 and R18 each PASS, 18 sequences**.
- Final pair reducer: **`pass=true`, `complete=true`, 72 pair records**, normal exit code **0**.
- **[0,1,1023,1024,1025]** and n=0 no-movement checks, real K/V prefix, full unused zero suffix, D4 at position 1024 onward, 1023→1026 continuous input-stream sequence, single-split p1, input mutation on the exact original pointer, and two real full-parameter weight update/restore rounds all passed.
- Largest observed pair `max_abs`: hidden **0.0625**, per-layer K **0.03125**, per-layer V **0.0234375**.
- Weight bytes changed: **36,465,619 BF16 scalar positions per update**. Sixteen full-one norm parameters have `actual_changed=0` because a small delta stays at representable BF16 value 1. Each got a real `add_` and monotonically increasing Parameter version; packed versions were recomputed and actually used. That rounding-to-same is not misreported as every norm value changing. Strict restore to the common native state was checked.
- Paired `before/after/replay_after` views may share a native position; they are confidence checks, not 72 independent random samples. No stale last-hidden-only comparison is used.

Final state evidence:
- [Complete paired JSON](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__results__state-exact-audit.json), SHA-256 `c52f603f05aaa6302ddd1e066e7f87653d7302dc7f70a81f77cfdafa4a453fe6`.
- [Normal reducer return code = 0](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__results__state-paired-reducer.rc).
- [R14 native worker PASS](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__evidence__state-r14-exact.log).
- [R18 native worker PASS](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__evidence__state-r18-exact.log).
- [Paired max-abs/replay stdout](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__evidence__paired-reducer.log).
- [Exact private capture/replay source](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__scripts__private-state-capture.py).
- [GPU5 private-state clock samples](state-final-valid/fetched/runs__r18-stable-compare-vs-r14-ABBA-v1__late-state-v4__evidence__gpu-state-clock.csv).

Final original four-source hashes were independently compared with the completed paired JSON: all still exactly match.

No dashboard best/winner registration was performed, since this does not attain the overall >4000 target and does not justify a stable-winner claim. The actual in-run evidence is preserved without silently selecting a per-stage maximum.

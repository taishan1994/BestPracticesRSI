# R49 verified result

R49 is a source-level, exact-softmax reassociation for this **one current private query**. Every physically selected entity's entire D product is completed before any scalar exponent/normalization or V-D weighted accumulator update. The parent 16-key WMMA branch (D64 only) finishes all four D16 chunks before raw C[j] is read. Candidate uses one coefficient per corresponding **same selected physical key** and its own private q state; shared exp reads avoids repeated warp-shuffle transport. It does not join **different physical keys' embedding-D pieces** or change/source cross-query max/denominator. It does not apply a shared cross-V-D normalization shortcut: each output dimension still accumulates old_scalar*c + Σ(e_j * V_{j,d}) independently. D128 and all incomplete/local-only windows follow the already validated complete-D scalar semantics. selected/local overlap counted exactly once, top8/importance/actual-tail-mean block ranking and true causal exclusions remain unchanged. A readable union is not authority for any key.

Original public five reference cases were compiled and checked before timer: S1/S65/S127 zero error, S129 D128 error 0.001953125, S513 error 0.000244140625 all **zero invalid**, terminal R4_SMOKE_PASS. These are necessary initial checks, not claimed whole-native time or canonical evaluation.

Actual public whole-six benchmark (seed2026, ten warmups, each shape fifteen timed CUDA-event medians,128 MiB flush each timed invocation), parent R45 → child R49 → parent R45 on physical GPU7 with identity/hashes unchanged:

| Batch | complete-six median geometry ms | selected SM medianMHz | selected power medianW |
|---|---:|---:|---:|
| R45 parent first | 1.3010854986631215 | 2310 | 112.93 |
| R49 candidate (c7f1bc) | **1.2973350722140857** | **2310** | **119.575** |
| R45 closing parent | 1.2983759113404516 | 2310 | 123.94 |

Parent arithmetic control =1.2997307050017865ms. Ratio / child =**1.001846411(self calculated in source)** and **0.18433% less full-six total native median geometry** in this adjacent controlled window. It is faster than both nearby parents but very small incremental optimization, not global-first place. Clock modification isn't enabled and raw transitions idle/ramp recorded. Never describe peak fractions or observation of high clock at samples as all-trial lock. No configuration speed normalization was performed.

## Authentic evaluation on exact same file bytes

Current true source hash from scored child, canonical scorer backup, frozen child and candidate is **c7f1bcbdf405f97be6cbc65da33b5ae868640ee596ac6dcbfd76cdb956330e89**. Before initial c7f1 candidate copy, original old public source is hash-verified. Temporary canonical root uses same file (checked `/expected-candidate.sha`) in actual public original question-root directories. **Original check.py actually returned** `cuda_language: ok framework=cuda_wmma evidence=global_kernel,wmma` and terminal **PASS**, with saved `process_exit=0`. There is no relabel other parent's `RESULT: OK` or borrowed success. Original public source restored from pre‑evaluation backup and independently hashed to `182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f` after executing end‐trap. Concrete artifact locations are retained and byte equality checked again in `record_iteration.py`.

Actual resource audit for this unique R49 build **D64 76 regs / 4160 B shared, D128 51 regs / 0 shared, both stack & local zero**. The 64‑byte exponent cache does exchange modest register/shared cost for less shuffle communication but is not a claimed removal of already-nonexistent local spills. Large‑D D128 path remains full embedding complete per chosen j.

## Transport defect resolved alongside the real proof

The launcher originally encountered**Bash invalid pipefail at the start** from raw CRLF 38lines (Windows text newline conversion), never reached `check.py` or source backup. On normalizing only the launcher's line endings, SHA-preserving actual canonical check subsequently completed as above. Windows byte proof `od` confirmed first CRLF prior and LF later. `tools/shell_upload.py` plus the only one-line SFTP change in `remote_run.py` now converts only the **temporary upload copy** `.sh` to LF, removes no input file content, and cleans only created temp after copy/error. Six tests including default production-staging branch pass. A deliberately CRLF constructed five-code-line? counts irrelevant exactly with 13/10 bytes before and after, real payload outputs `CRLF_PRODUCTION_UPLOAD_OK` on authorized GPU7 and preserves original before/after SHA. That proves transport hygiene, not altered score semantics or evaluator/reference tolerance.

## Verdict and unresolved work

R49 is consistent with exact chosen physical entity D before normalized coefficients and verified **native ~0.1843% improvement and matching full original shape canonical PASS**. It is appropriate legal next parent under the protocol. Even so, complete native full-six ~1.297335ms is still much greater than strict target **〈0.072 ms〉**. The user goal is unfinished. Any next candidate must compile, pass public small differentials, measure complete original six adjacent parents and then if materially helpful verify all original shape canonical exact bytes with public old source restoration. No borrowed optimization traces outside this working code/own logged data used. R46 and R48 negative iterations are not silently repackaged into positives, and actual R45 previous lineage remains history.

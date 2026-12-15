# Source audit (2026-12-14 UTC)

## Original KernelBench prompt is not the same as local OptimizationRSI budget

- `PROMPT.txt` under the official task does **not** say `max_candidates=40`, `max_gpu_hours=12` or `max_wall_clock_hours=12`. It says (verbatim, at the final line): `'done. Take as long as you need.'`
- A fresh read of the pinned GitHub upstream master raw file at https://raw.githubusercontent.com/Infatoshi/kernelbench.com/master/benchmarks/cuda/problems-rtxpro6000/01_glm52_fused_moe/PROMPT.txt was saved as `upstream-prompt-current.txt`. It and the local prompt both have SHA256 `db3acaa8c84f02a87b4b90040a424cc242d8c91c02b4df8f3948918f39c32823`. It does not dictate a max candidate limit.
- Only checker/benchmark applies PASS, warmup=10 and 15 measured event samples; `check.py:60`'s "1800s check budget" is an analytical comment about the computational cost of checking full shapes. Neither evaluator sets maximum model-attempt or total wall time limits in this task.
- The local **project** `task.yaml` (relative `projects/codex_kimi31pro_GLM-5.3-Fused-MoE/task.yaml`, initialized 2026-12-13) says these under `budget`: max_gpu_hours=12, max_wall_clock_hours=12, max_candidates=40, confirmation_gpu_hours=2, max_rounds_without_gain=5. This is OptimizationRSI **local task-card** data, not original prompt data.
- Generic OptimizationRSI/task template at `../../OptimizationRSI/README.md` uses `null` placeholders for these budget fields. It does not itself hard-code 40 or 12h either. Contradicting local closeout descriptions failed to correctly attribute these separately.
- The user's AGENTS.md objective (strict improvement over published leaderboard) has no `40 / 12h` statement. That objective remains unfinished while C40 score 0.0890 is under 0.1440; do not escalate a local optimization budget ambiguity into a fabricated official completion/inability claim.

## Corrected action

Preserve `task.yaml` unchanged pending clarification of its local values/provenance. No artificial renaming/actually changing official files. Replacing 'official requires capacity exception' or 'goal cannot be progressed' with this explicit source distinction. Pending clearing the local budget's meaning, the target itself is open; the next decision must follow this recorded evidence and full objective, not the previous stop-only bookkeeping. We do not call goal complete.


Upstream URLs and command used: `curl -fsSL https://raw.githubusercontent.com/Infatoshi/kernelbench.com/master/benchmarks/cuda/problems-rtxpro6000/01_glm52_fused_moe/PROMPT.txt`; hash verified 2026-12-14T01:40:19Z. It is not an assertion about *all possible private upstream harness/wall time policies*. The evidence here is exact GLM task YAML/prompt and available official checks, not inference from aggregate leaderboard model traces.

This audit reprimands the prior blocked story while not authorizing silent local task budget modification. Distinguish 'how much optimizing takes' from 'what check accepts'. Keep actual PTS0.0890 and no change to official evaluator/performance model.

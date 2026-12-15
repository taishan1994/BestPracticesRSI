# R069 host preparation / retry ledger

- The first `gates-v1.log` / `gate-result-v1.json` are retained as a failed **host**
  gate run. The copied checker used `Path(__file__).parents[2]` from
  `runs/r069.../native_problem`, which does not resolve to the project evaluator root;
  `native-check-v1.log` therefore ends in `ModuleNotFoundError: No module named 'src'`.
  It failed before importing the candidate or initializing CUDA: 0 N64 forwards,
  0 native cases, 0 audits, 0 memory-safety runs, 0 timing samples and 0 official score.
  This is not a candidate numeric failure and is not reported as native54 having run.
- The v2 driver preserves all seven cloned files without rewriting them. It invokes
  the same unchanged native checker by its absolute original problem path so its
  documented project-relative evaluator imports resolve correctly. Its working
  directory remains the fresh clone for problem.yaml, source collection and the new
  `cuda_language.json`/`framework.txt`. Original source files and both N64 binaries
  remain hash-guarded; solution/reference imports are the original N64 problem, keeping
  its pinned SO path rather than accidentally compiling a different clone in the R068
  build directory. Audit model imports explicitly use the same original problem.
- This correction changes only host path resolution. It is not a timing repeat and not
  a rejected-kernel retry. The v2 run proceeds to nine independent audits only after
  the real native54 check passes. No C011 or trajectory point is authorized.

# Candidate capacity closeout (C40 formal)

- C01-C43 attempted; `max_candidates=40` is exhausted. No further optimization candidates should be opened without a different contract.
- Formal C18 and C40 snapshots and raw `check.py`, `benchmark.py` evidence are the reproducible result set.
- C40 is exactly the current formal source `glm52_cublas_grouped.cu` and extension `glm52_c40_official` in `solution.py`.
- C41-Lt micro probe no usable output. C42 fixed parent-control screen had no preferable gain. C43 exact-FP convert integration performed all real experts yet severe composability overhead and rejected full-shape latencies. Neither receives official score.
- Do not create C44 or retroactively renumber attempts. C40 total score = 0.0890, strictly lower than target >0.1440. This checkpoint does not claim to have solved the leaderboard goal.

## Budget source correction

Local `max_candidates=40` remains published in task.yaml. However it should never have been described as original KernelBench official limitation. The upstream PROMPT.txt and identically hashed current raw master explicitly say `Take as long as you need`. Local project closeout policy is not the official score gate; see runs/budget-provenance/FINDINGS.md. This corrects the earlier blocked reasoning, not validated C40 evidence.

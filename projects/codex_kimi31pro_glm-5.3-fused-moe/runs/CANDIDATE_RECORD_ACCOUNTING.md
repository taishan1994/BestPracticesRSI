2026-12-13T17:40:46Z
# Candidate and stop accounting

- Candidate IDs attempted/started locally: C01 through C43. The project task.json max_candidates is 40. C18 was admitted, then C40 was admitted at 0.0890.
- IDs are not promotions. Confirmed official chain C08 0.0611 -> C14 0.0655 -> C15 0.0694 -> C17 0.0743 -> C18 0.0837 -> C40 0.0890.
- C39 mathematically correct but slow full expert WMMA path. C41 Lt grouped never got usable matrix outputs. C42 had in-situ synchronization failures followed by a correct parent-control but no stable improvement. C43 proper WMMA integration numerical identity but clear latency regression, not official PASS or a score.
- Do not open more candidates. A capacity exception would require the underlying task contract to be extended; this final checkpoint reports completed permitted work and the actual target gap, not completion of the >0.1440 objective.
- Irrelevant tooling startups, syntax failures, headers mismatches, incomplete `NOT_SUPPORTED` API probes should not be confused with scored candidate gates. All raw logs and parent/control snapshots kept.
- Time is not being computed automatically from log epochs as actual GPU hours because that would overstate device use. No new budget utilization claim.


C43 final screen: actual native full-MoE output bitwise-equal to the C18 control for all compared cases (T=512/1000/2048/4096/8192). Timings were largely worse, including 17.712352 vs 147.981476 ms at T8192; reject and preserve C40 as official best 0.0890. This is not a full official CHECK/BENCH run, and highest reached ID is C43 not a third admitted extension.

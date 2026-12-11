# BestPracticesRSI manuscript

The manuscript uses the official NeurIPS 2026 single-column style in preprint mode. Replace the author line in main.tex when the author list and affiliations are confirmed. Public artifact links are pinned to the repository snapshot used for this draft.

Build from this directory with pdflatex main.tex twice, or with tectonic main.tex. The manuscript embeds the original framework and Kimi AgentX frontier figures directly from the repository. With Matplotlib installed, run python plot_deepseek.py to rebuild the DeepSeek plot from its archived tables and python plot_supporting.py to rebuild the Qwen, FA4, and Kimi-Linear plots from the Dashboard trajectory records. The FA4 chart also includes the separately archived same-clock R15 retest values.

The knowledge-library diagram uses PaperBanana's reference, planning, rendering, and critique workflow with a hosted image generator. The official PaperVizAgent backend was unavailable without provider credentials.

The analytical study uses [Simulation snapshot 6feedd7](https://github.com/taishan1994/Simulation/tree/6feedd7c0a772a3999ceba2c199185a41dabd816). To rebuild the AgentX simulation figure, run python plot_simulation.py with Simulation checked out beside BestPracticesRSI. Use --simulation PATH if it resides elsewhere. The model comparisons reproduce archived assumptions and measurements. The DeepSeek fusion series used there has a separate evidence record from the confirmed non-fusion result.

Run python plot_theory_bars.py to regenerate the FA4 roofline, fixed-8K service, and matched-concurrency AgentX bar charts. It accepts the same --simulation option and reads each reference value and measured bar directly from that snapshot.

## Claim and evidence map

The manuscript follows the method-improvement route from Best-Paper-Writing-Skill. Its central problem is that a candidate can look faster in isolation while leaving a different service bottleneck unchanged. The experimental unit is therefore a change paired with an explicit protocol, a comparator, and an adoption decision.

| Claim | Where presented | Evidence boundary |
| --- | --- | --- |
| Hardware checks, project rounds, and workflow revisions form two connected loops | Figure 1 and Method | Repository contracts and evolution logs |
| Knowledge entries preserve provenance and their use in later rounds | Knowledge-library figure and Method | Category and tag policy, usage records, and Dashboard counts |
| The confirmed DeepSeek recipe improves fixed-8K throughput by 33.17% and 30.81% | Abstract, main experiment table, and DeepSeek trajectory | Retested baseline and clean rebuild under the archived mean-latency gates |
| The same record structure supports service and operator projects | Main experiment table and appendix trajectories | Comparisons retain distinct baselines, units, and gates |
| Theoretical estimates help localize limits and need calibration near the service frontier | Analytical methods and theory-versus-measurement results | Peak and shape assumptions, independently measured workload points, and two seeded replay windows |
| Project results can change the evaluation procedure itself | Workflow revisions | Qwen concurrency and Kimi-Linear paired-latency records |

The paper is a retrospective case study. It leaves a causal comparison of the full workflow, an estimate of reuse efficiency, and tail-latency validation for separately designed experiments.

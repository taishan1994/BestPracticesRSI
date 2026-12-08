# Optimization plan — Qwen4-35B-A3B / PRO 6000 Blackwell

## Current checkpoint

- Target: node 205-31, physical GPU 0 only; user says previous hardware acceptance passed. GPUs 4–7 are serving another model and are excluded; GPU 3 is MIG-configured.
- The pinned official Qwen/vLLM configuration ran locally with FP8, TP1, NVFP4 KV, FP8 indexer, prefix caching and MTP3. See [deployment recipe](../configs/reproduction-recipe.md).
- The current optimization protocol uses 8,192→1 with mean TTFT ≤2 s and 8,192→1,024 with mean TPOT ≤30 ms. [Fixed-length protocol](../benchmarks/mean-sla-frontier.md).
- The confirmed local reference uses a 16,384 batch token budget. Three pairs reproduced gains at C8 prefill and C47 decode. Three independent C58 decode runs also passed. [Paired verification](mean-sla-bt16k-verification.md), [C58 results](mean-sla-bt16k-limit.md), [24,576 screening](mean-sla-bt24k-screen.md).
- With Triton MoE, BF16 GDN and MTP3, C64 delivered the highest three-seed mean Decode throughput at 2,237.74 output token/s, while C66 was the highest concurrency that passed all three seeds. The next screen passed C72 and crossed the 30 ms mean TPOT limit at C74. [BF16 evidence](gdn-bf16-verification.md).

## Baseline and frozen provisional protocol

Use `configs/reproduction-recipe.md` with the target node's pinned image digest and ModelScope commit. Run `benchmarks/workload-matrix.md` as a provisional synthetic text-only reference: 1,024 input tokens / 256 output tokens, concurrency 1, 4, and 8, fixed prompt seed 20261207, three independent runs per cell, with warmups. Record per-request TTFT/TPOT, request success, output tok/s, wall time through tail drain, GPU memory, utilization/power/clock/temperature, and full server configuration. This is not a production SLA result; production workload and acceptance thresholds remain unset.

## Optimization hypotheses after the official baseline is verified

1. **Prefill-focused:** removing `--disable-flashinfer-autotune` may improve prefill at the cost of startup. Compare only after warmed service; preserve the official default as control.
2. **Decode-focused:** test MTP draft depth 1, 2, 3, and (only if officially supported by this build) 4 under identical prompts. Hypothesis: higher draft depth increases accepted tokens but may add verification overhead and memory pressure.
3. **KV-cache tradeoff:** compare model-native NVFP4 KV with FP8 KV only if both are supported. Measure long-context quality and concurrency/throughput; never promote a faster cache dtype without correctness checks.
4. **Scheduler:** after single/concurrent profiles identify bottleneck, sweep `max_num_seqs` and batched-token budget in a small bounded matrix; do not tune these before the official baseline loads reliably.

Each candidate changes one factor and uses one test round on GPU 0 with the fixed protocol. Run one Prefill measurement and one Decode measurement for the round using the same configuration and seed. Keep the control, failures, launch command, image/model identity, logs, and raw metrics. Report each gain under the measured protocol.

## RSI and Dashboard work

Every completed candidate should generate an iteration JSON from `dashboard/templates/iteration.json`, link its run folder, and pass `python -m dashboard check`. If the experiment exposes a reusable RSI issue, implement a targeted framework change, validate against the relevant fixture/tests, and record it using `dashboard/templates/change.json`; don't change the scoring contract in the same run that it evaluates.


## Methodology application and session handoff (2026-12-07)

This target uses Qwen4 MoE on one physical GPU with TP=1. The SGLang/H20 methodology's distributed EPLB, EP placement, cross-node migration, and overlap procedures do not directly apply. Retain its workload-first discipline: after baseline measurements, choose one batch/MTP variable based on observed bottlenecks; record batch × MTP behavior and accepted-token/output correctness before considering any gain. Apply dense feedback by stating a falsifiable hypothesis and selecting the smallest diagnostic that separates competing explanations. Apply SEIS by verifying per-file code identity and the handoff before each round, preserving parent/baseline references and rollback steps, and keeping research checkpoints separate from a confirmed best.

The image-pull handoff preserves the setup checkpoint before inference. [Historical handoff](sessions/2026-12-07-runtime-image-pull/handoff.md).

## First baseline observation and MTP screening hypothesis

On 2026-12-07, the first formal sample for concurrency 1 and seed 20261207 completed 50/50 requests with 256 generated tokens each and zero reported errors. The run took 82.01 s, produced 156.08 output tok/s, and reported TTFT P50/P95 of 145.56/271.96 ms, and TPOT P50/P99 of 5.77/6.25 ms. Effective generation prompts ranged from 920 to 1,047 tokens after rendering and tokenization. The server used the same 1,024-token dataset setting for every request. Raw evidence is on the target in runs/baseline-20261207T101058Z/c1-run1/result.json and formal.log. This is the first sample in the frozen matrix.

The MTP3 acceptance reported for positions 1/2/3 in this run was 67.02% / 30.43% / 9.21%. If that pattern persists, first screen MTP2 against MTP3. Removing the third draft could reduce compute while also shortening some accepted spans. Compare output throughput, TPOT, TTFT, errors and actual generated lengths at the same seeds and cache state. Capture acceptance length, draft counts and warmup JIT events. Keep this first observation as the hypothesis source. Use independent paired runs for confirmation, and recheck all smoke cases on the candidate.

## Queued MTP2 screening

At 10:16 UTC, server task 1209931 began waiting for the baseline GPU lock. Evidence directory: runs/mtp2-screen-20261207T101626Z-c0CH3v. The preflight requires nine valid control results and third-position acceptance below 15% in at least two of the three concurrency-1 control runs. The 15% threshold is a screening rule for deciding whether to spend GPU time, rather than a performance promotion criterion.

The candidate uses the control container's immutable image digest and verifies the control protocol hashes. It derives the candidate command from the control with one model parameter change, from three to two MTP draft tokens. The candidate uses an isolated container name and artifact path while sharing the same GPU and endpoint in sequence. It runs the same smoke checks and nine workload cells. On exit, the script stops the candidate and attempts to restart the original control container. Retain the candidate's results and decide on a separate paired confirmation after screening.

### Initial concurrency-1 repeats

All three control runs at concurrency 1 completed 50/50 requests with zero recorded errors. Output throughput, in seed order, was 156.08, 155.00, and 155.15 tok/s. TTFT P50 by run was 145.56, 175.07, and 149.21 ms. Third-draft acceptance was 9.21%, 8.43%, and 8.78%. This supports the MTP2 screening hypothesis. Concurrency 4 and 8 measurements are still pending.

The comparison tool is benchmarks/compare-vllm-matrices.py. It checks nine cell pairs against the protocol and matches model/tokenizer IDs, endpoint, load settings, and ordered effective input lengths. It retains SHA256 for each input JSON and reports paired deltas per seed with the median and range by concurrency. One actual result passed validation, and a fixture replay rejected a one-token input-length mismatch. Its output remains a screening observation until separate paired confirmation.

## FlashInfer autotuning screen for Prefill

The measured Prefill configuration uses Auto MoE, MTP3, and a 16,384-token batch budget. The candidate removes only `--disable-flashinfer-autotune` from that exact command and retains timestamped startup logs separately from the warmed benchmark. Reuse the measured seed 1003 reference for the 8,192→1 C8 point and the 8,192→1,024 C47 guard point. Both have N=10C formal requests and zero prefix-cache hit increments. Use the existing 2,000 ms mean TTFT and 30 ms mean TPOT limits.

The generated command passed the offline comparison against the recorded reference. PID 1860122, log `runs/mean-sla-prefill-autotune-job.log`. The screening comparison uses one seed and a separately timed reference. [Reference report](mean-sla-bt16k-verification.md)

The candidate started on GPU 0. The pinned engine entered the managed FlashInfer autotune path at 02:45:02 UTC on 2026-12-08 and reported API readiness at 02:46:08 UTC. The engine initialization log covers profiling, KV cache allocation and model warmup in 222.23 seconds. These events establish that autotuning ran before the warmed workload. Raw startup and workload evidence is under `runs/mean-sla-prefill-autotune-screen-20261208T015709Z-6HtEAA` and `runs/mean-sla-mtp3-prefill-autotune-20261208T024026Z-NefIed`.

The warmed C8 Prefill and C47 Decode screen completed all 1,100 formal requests with exact lengths and zero added prefix hits.

| Workload | Control → autotune throughput | Change | Control → autotune mean latency |
| --- | ---: | ---: | ---: |
| Prefill C8 | 34,093.78 → 34,067.05 input token/s | −0.08% | TTFT 1,858.73 → 1,860.44 ms |
| Decode C47 | 1,772.77 → 1,741.09 output token/s | −1.79% | TPOT 24.75 → 25.19 ms |

Both sides met the mean limits. Prefill P95 TTFT was 1,921.95 and 1,925.10 ms. This single-seed comparison shows no warmed throughput gain from autotuning. Keep the measured Auto MoE configuration. [Raw comparison summary](mean-sla-prefill-autotune-comparison.json)

## Execution profiling at the Decode latency boundary

The paired 16,384 run at C73 reached a mean Decode TPOT of 30.15 ms. The queued 20,480 batch-budget test was canceled before acquiring GPU 0. The next round profiles the pinned BF16 GDN and Triton MoE configuration with one Prefill wave and one Decode wave. The Decode wave supplies an initial mixed window and a steady Decode window from the same requests. Compare actual scheduled tokens and request shapes, GPU gaps, explicit memory transfers and their overlap with kernels. [Execution diagnosis](bf16-execution-diagnosis.md)

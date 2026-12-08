# Session handoff — 2026-12-07 runtime image pull

## Objective and state
Continue the Qwen4-35B-A3B experiment on host `compute-a.invalid`, under `/home/redacted1/pro6000_qwen3_35b_a3b`. ModelScope FP8 weights are validated at pinned commit `f44e3a280472df559d027095c04e95f03bdd8657`: 33 shards and all 64,361 indexed tensor keys. The model symlink points to `/data/relocated-models/...`; physical GPU 0 is the only permitted experiment GPU and was last observed at 97,344 MiB free / 0% utilization.

The official `vllm/vllm-openai:qwen4` pull is active in the current tool session (session ID 2454). It was started in the foreground over SSH at 09:17 UTC. Several layers have reported `Pull complete`; do not infer the total remaining bytes from `docker system df`. Resume by polling that session and check `docker image inspect` after it exits.

## Locked experiment contract
- ModelScope revision: `f44e3a280472df559d027095c04e95f03bdd8657`.
- Image identity: official Qwen4 tag, immutable digest still pending; record the digest as soon as available.
- Physical GPU: 0 only. The user reports prior hardware acceptance; no acceptance artifact was located, so do not claim independent acceptance verification.
- Provisional synthetic workload: fixed 1,024 input / 256 output, concurrency 1/4/8, seeds 20261207–09, warmup and repetitions in `benchmarks/workload-matrix.md`. Production SLA remains unknown.
- No baseline metrics exist yet. Keep null values null; no candidate can be marked confirmed without quality, stability, and paired performance evidence.

## Methodology decisions for this target
Qwen4 is MoE, but the current target is a single-GPU TP=1 deployment. The H20 MoE guidance on distributed EPLB, EP placement, migration, and cross-node overlap does not transfer directly. Use its transferable principle: characterize the actual batch/MTP workload first, then choose one bottleneck-specific variable. If later testing MTP, record accepted tokens, output behavior, and batch × MTP latency/throughput, and require an end-to-end paired confirmation. The dense-feedback method applies by writing a falsifiable hypothesis, choosing the smallest diagnostic that distinguishes it, and preserving counterevidence. SEIS applies by checking this checkpoint and hashes before each resumed round, preserving a parent reference and rollback route, and keeping research observations separate from a confirmed best.

## Next discriminating action
1. Finish image pull; record immutable digest and runtime version.
2. Run `configs/serve-qwen4-gpu0.sh`; it enforces complete weights, no duplicate experiment container, GPU 0 idleness, and loopback-only port 18000.
3. Run API/model-list and short correctness smoke checks before benchmarking; retain logs and actual outcomes.
4. Execute the frozen baseline matrix. Only after a deployable baseline exists, screen one optimization factor at a time and confirm with paired same-GPU runs.

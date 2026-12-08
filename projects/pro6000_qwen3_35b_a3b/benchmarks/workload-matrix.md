# Provisional single-GPU inference measurement matrix

Purpose: establish a reproducible first baseline for Qwen4-35B-A3B-FP8 on one RTX PRO 6000 Blackwell. The user's production workload and SLA have not been supplied, so these synthetic text-only figures are engineering reference points, not production claims or acceptance gates. Freeze this protocol before measurement; if production workload becomes known, add a separate scenario.

## Resource / build

- Assigned device: physical GPU 0 only (UUID in `reports/initial-inventory.md`).
- Recipe source: official vLLM Qwen4 recipe; pinned image digest and checkpoint revision in run metadata.
- Keep model, image, prompt set, tokenizer, sampling and cache state identical within a comparison pair.

## Scenario A — interactive decode

- Input: 1,024 tokens, output: exactly 256 tokens, synthetic deterministic prompts, seeds 20261207, 20261208, and 20261209 (one per independent run; fixed across candidate configurations).
- Concurrency: 1.
- Warmup: 5 requests; formal sample: 50 requests per independent run; 3 runs.
- Record TTFT and TPOT p50/p95/p99, output tokens/s, error count, peak allocated/reserved GPU memory, server logs and GPU telemetry.

## Scenario B — concurrent throughput

- Same fixed 1,024 input / 256 output token length contract and sampling.
- Concurrency: 4 and 8, sequential on the same server, no simultaneous benches.
- Warmup: 5 requests; formal sample: 100 requests per independent run; 3 runs per concurrency.
- Report total generated tokens / formal wall time (including tail drain), completed requests/s, output tokens/s, TTFT/TPOT percentiles, errors, peak memory and telemetry.

## Quality and constraints

- Separately perform API readiness, short chat generation, reasoning parser, tool-call parser, and image-input smoke where supported; do not mix correctness requests into performance samples.
- Record fixed model sampling defaults plus any overrides. Compare answer quality against the same model/build baseline using a fixed prompt and token-level or task checks; no absolute capability claim is implied by synthetic load.
- User reports prior hardware validation; this experiment does not rerun whole-node acceptance. Do not touch GPUs 1–7.
- SLA tier, allowed error rate, production prompt mix and quality threshold remain unset pending task owner inputs; do not label these provisional synthetic runs as SLA-passing.


## Saved observations

The nominal input length applies to the benchmark dataset. Chat formatting and tokenization can affect the server's effective prompt size. Each result preserves reported input and output lengths, error strings, and TTFT, TPOT, and ITL p50/p95/p99. The matrix summary treats missing results, request errors, and deviations from the 256-token output contract as incomplete or invalid. These rows remain available for diagnosis.

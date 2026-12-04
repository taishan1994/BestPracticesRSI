# AgentX C20 quality and promotion gates

## Before formal comparisons

- Use the same local tokenizer files, model/draft checkpoint identities and real speculative verification across the three deployments. Record source differences and keep experimental runs isolated from online traffic and caches.
- Each endpoint must return the expected model, valid non-streaming and streaming OpenAI chat responses, and complete a repeated deterministic prompt probe with expected content. Confirm the configured reasoning and tool parsers with structured responses and terminal usage. Exercise one request representative of the long-context range and confirm no truncation or overflow.
- Run `python quality/smoke_api.py http://NODE_IP:28180 > smoke.json` with the shared experiment key in `VLLM_API_KEY`. The default long request requires at least 65,536 prompt tokens by server usage. For E01, repeat on both replica ports in addition to the ingress. A successful smoke sample is interface evidence; capture separate server-side evidence for reasoning parser coverage and for PD KV transfer. Restart the experimental engine and clear only that experiment's cache before formal cold measurements.
- For PD, confirm P returns remote KV state and D successfully consumes it on the selected transport. Confirm a cancelled smoke request does not leave a permanent queue slot or leaked cache lease.
- The three-way report includes valid measured absolute results even when a topology misses the SLA. Missing or failed runs get a reason and evidence rather than a synthetic metric.

## Before promoting a PD candidate

- Budget permits two screening candidates. Change one factor at a time. Diagnose from E03 running/waiting counts, KV occupancy and transfer evidence, prompt and generated token rates, and timestamp distributions before choosing candidates.
- Use InferX Base, TTFT ≤ 2000 ms and TPOT ≤ 70 ms on the same successful request, at least 95% of all formal requests meeting both, and no more than 1% errors including cancellation and timeout; report rejection and incomplete measurement separately.
- At least three independent paired runs, seeds 42, 43 and 44 (same seed within each pair), with alternating A/B ordering. Each formal 1200-second run requires at least 100 finished profile requests and complete drain timing. A 95% paired Student-t interval on per-pair percentage gain in eligible output tokens/s must have lower bound above 5% to promote. Insufficient samples or zero baseline goodput prevent a relative promotion claim.
- Run `python benchmarks/compare_pd_pairs.py pairs.json` after saving six reports from `report_agentx.py` with both SLA limits. For each of the three entries record `seed`, `order` (`baseline_first`, `candidate_first`, `baseline_first` in sequence), and `baseline`/`candidate` paths relative to the manifest. The comparator retains each run's ID and flags the statistical gate only; the remaining release decisions still require measured identity, quality and stability evidence.
- Recheck text, streaming, reasoning, tool calls and long contexts on both baseline and candidate. Preserve evidence of failures, worker restarts, OOM, timeout and state cleanup. A candidate that improves a local timing metric without passing all gates remains a screening observation.

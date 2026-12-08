# Reproduction recipe: official Qwen4 vLLM single-GPU FP8

Source: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000&strategy=single_node_tp&preset=baseline (accessed 2026-12-07)
Upstream artifact: `vllm/vllm-openai:qwen4`; checkpoint `Qwen/Qwen4-35B-A3B-FP8`.
Target adaptation: one RTX PRO 6000 Blackwell Server Edition (SM120), physical GPU 0 only. The selected upstream configuration explicitly targets one RTX Pro 6000.

See [research handoff](../reports/deepresearch-handoff.md) for the selection rationale and [baseline launcher](serve-qwen4-gpu0.sh) for the command. The pinned image manifest is `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` and the ModelScope FP8 revision is `f44e3a280472df559d027095c04e95f03bdd8657`. Local startup and chat, reasoning, tool calling, and image smoke passed. The [SPEED-Bench baseline](../reports/speedbench/full-baseline.md) and [fixed-length baseline](../reports/mean-sla-mtp3-baseline.md) contain the measured workload results.

## Target architecture support

The official vLLM Day-0 support article describes the FP8/NVFP4 QSA path on SM12x, including the CAKE backend observed on the local GPU. The article's B300 results provide hardware context for the protocol. Local measurements use the RTX PRO 6000 SE.


## External performance comparison

ReproduceRSI upstream revision reviewed was `f36cf97316f20de40ef8d83db1e5327733ebbd9f`. Its offline numeric evaluator requires a positive reference metric and compares reported conditions for each repeat. The official RTX Pro 6000 recipe supplies configuration. The Day-0 article reports B300 results. This project established a local baseline on GPU 0. If condition-matched measurements become available, capture their workload, accelerator SKU, metrics and repeat count before passing them to the upstream evaluator.

The merged upstream verification supplies a Workstation Edition result for the same vLLM build and a documented random 8k→1k CLI workload. The published shard checksums match across the two checkpoint hosts. The Server Edition retest completed all four concurrency settings and 1,376 exact-length requests with zero added prefix hits. Each setting has one observation. The Workstation and Server Edition results have different accelerator variants, power limits and drivers. [Upstream verification](https://github.com/vllm-project/vllm/pull/72211), [local report](../reports/pr72211-random-8k-protocol.md), and [verified results](../reports/pr72211-random-8k-result.json).

## Confirmed local tuning

Add `--max-num-batched-tokens 16384` to the baseline serving command. The measured configuration uses MTP3 and the original image, model mount, and GPU selection. On the target, Docker stores this command in `qwen4-pro6000-gpu0-bt16k`. The confirmed scope covers fixed 8,192→1 at C8 and fixed 8,192→1,024 at C47 and C58. The C58 result covers three independent seeds. [Paired verification](../reports/mean-sla-bt16k-verification.md) and [C58 verification](../reports/mean-sla-bt16k-limit.md).

For fixed 8,192→1,024, the measured decode configuration adds `--moe-backend triton` to the tuned command. Its existing container is `qwen4-pro6000-gpu0-moe-triton`. At C64, three independent restarts met the 30 ms mean TPOT limit and averaged 2,066.25 output tokens/s. C65 met the limit in two of three runs. Across three setup pairs, Triton changed throughput by +7.66% at decode C47 and −3.34% at prefill C8 relative to auto MoE. [Triton MoE paired verification](../reports/mean-sla-moe-triton-verification.md) and [C64 verification](../reports/mean-sla-moe-triton-limit.md).

For the fixed-length Decode workload, the verified BF16 variant additionally sets `--mamba-ssm-cache-dtype bfloat16`. Its container is `qwen4-pro6000-gpu0-moe-triton-gdn-bf16`. Three independent pairs measured a 7.97% gain at C64 and C66, with average output throughput of 2,237.74 and 2,215.95 tokens/s. BF16 passed the average TPOT limit in all three runs at both concurrencies. Matched Prefill throughput changed by −0.10% within Triton MoE. The Prefill recipe remains Auto MoE. [BF16 verification and quality evidence](../reports/gdn-bf16-verification.md).

For a manual service switch, first check that no benchmark holds `runs/gpu0-baseline.lock`. Stop the project service and run `docker start qwen4-pro6000-gpu0-bt16k`. Wait for HTTP 200 from `http://127.0.0.1:18000/v1/models` and run `python3 quality/smoke_api.py <new-output-directory>`. To roll back, stop the tuned container, start `qwen4-pro6000-gpu0`, and repeat the same checks. Both use the same GPU and loopback endpoint.

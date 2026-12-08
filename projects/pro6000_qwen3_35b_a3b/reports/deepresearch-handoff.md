# Qwen4-35B-A3B / RTX PRO 6000 Blackwell — DeepResearchRSI handoff

Date: 2026-12-07 (Asia/Shanghai)
Target: one NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 96 GiB class); node `205-31`; assigned physical GPU 0 only.

## Question and result

The official Qwen4-35B-A3B repository and official vLLM Recipes entry exist. For NVIDIA, the recipe prescribes the `vllm/vllm-openai:qwen4` image and the official FP8 checkpoint (`Qwen/Qwen4-35B-A3B-FP8`), tensor parallel size 1, native NVFP4 KV cache, FP8 indexer cache, Qwen4 reasoning/tool parsers, prefix caching, and MTP with 3 draft tokens. This is the best evidence-backed starting baseline found for single-GPU Blackwell deployment. The recipe labels its default configuration for B300, so using it on PRO 6000 is a target-hardware adaptation to be validated locally, not a claimed condition-matched reproduction.

The vLLM recipe states 39.7 GB GPU-resident FP8 weights and 20.5 GB host RAM for the N-gram table (plus runtime headroom); it documents one-GPU Blackwell as a supported target class. Official command and contextual notes: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B . Official model card and weights: https://huggingface.co/Qwen/Qwen4-35B-A3B and https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 .

## Candidate baseline (to validate on node)

```bash
export VLLM_USE_RUST_FRONTEND=1
vllm serve /data/relocated-models/gob001915/pro6000_qwen3_35b_a3b/models/Qwen4-35B-A3B-FP8 \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len auto --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

The official recipe notes `--disable-flashinfer-autotune` speeds startup; removing it may improve prefill. Text-only mode should be used only when the task contract excludes image/video/audio input. Keep full default multimodal support for the first correctness smoke unless the eventual frozen workload is text-only.

## Evidence boundary / open items

- Public independent single RTX PRO 6000 anecdotes exist, but do not supply a sufficiently controlled workload/protocol to replace a target-node baseline; they are not used as performance claims.
- The recipe's rendered default targets B300. Verify support and actual selected kernels on the installed `qwen4` image and PRO 6000 (SM120).
- No target checkpoint was present in the inspected server model directories. Download the official FP8 checkpoint and record immutable revision and file inventory/checksums.
- User says previous hardware acceptance passed; artifact/reference not yet located. This project run is restricted to idle GPU 0 and does not repeat whole-node hardware testing.
- Freeze workload, SLA, quality policy and budget in task.yaml before formal comparison; values are not inferred from the recipe.

## Target-SKU kernel confirmation (2026-12-07 follow-up)

vLLM's official Day-0 support note explicitly says native NVFP4 QSA serving is supported on SM89, SM90, SM10x and **SM12x (RTX Pro Blackwell)**, with CAKE kernels on SM12x. The target node's GPU is an NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120), so the official software path includes the target architecture. This resolves the earlier architecture support uncertainty; it does not substitute for local launch and benchmark validation.

The official Day-0 article repeats the NVIDIA command and the FP8 checkpoint footprint (39.7 GB GPU model, 20.5 GB host N-gram table), and reports 514 output tok/s for one request on B300 under SPEED-Bench; that B300 number is external evidence only and must not be presented as a PRO 6000 result. It also reports MTP3 acceptance of 2.25 tokens/step on B300. Source: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b (accessed 2026-12-07).

The earlier vLLM Recipes entry's rendered default was B300. We now use the Day-0 article's explicit SM12x statement as the target-kernel compatibility evidence, and the recipe's command as the deployment baseline.

## RSI 工具接入边界（2026-12-07）

本地 `DeepResearchRSI/README.md` 和 `ReproduceRSI/README.md` 都说明它们是接入适配器，不包含上游实现。已检查的 upstream README：DeepResearchRSI 将自己描述为研究工作台，并说明当前处于“规范先行 + 首个研究任务已完成”、服务实现待补（https://raw.githubusercontent.com/taishan1994/DeepResearchRSI/main/README.md）；ReproduceRSI 将自己描述为 Benchmark 复现的外层执行/证据管理，通用离线评估原型与实际 GPU 后端分开（https://raw.githubusercontent.com/taishan1994/ReproduceRSI/main/README.md）。

因此，本项目现阶段的 DeepResearch 证据是可追溯的官方技术资料与本地研究交接报告；没有声称调用了在线 DeepResearch 服务。复现通过固定官方 vLLM 配方、ModelScope revision、GPU0 服务脚本和冻结负载矩阵进行 day-0 本地适配；没有声称运行 ReproduceRSI 的 SpecPilot 或其离线原型。镜像完成后用实机 smoke 和 benchmark 生成运行证据，再依据本地 Dashboard 记录。

## RTX Pro 6000 官方专用配方

已获取官方 RTX Pro 6000 参数化配方，页面渲染头明确选择单卡 RTX Pro 6000。部署参数与当前脚本一致。此前 B300 入口的证据仅作历史记录。来源和版本见 research-bundle/REPORT.md。

12 月 8 日复查补充了 vLLM 官方合并的 Workstation Edition 性能验证。其 8k 输入、1,024 输出随机负载拥有明确的并发、样本数、预热数和客户端命令。本机按该方法复测，并将 450 W Workstation Edition 与 600 W Server Edition 的部署和功耗差异记录在案。 [合并验证](https://github.com/vllm-project/vllm/pull/72211) · [本机复测方案](pr72211-random-8k-protocol.md)

# C40 source-bound retained artifact

This snapshot builds or preserves the current formal candidate, **not** a new experiment.

- Live source: `benchmarks/problems-rtxpro6000/01_glm52_fused_moe/glm52_cublas_grouped.cu`
- Equivalent original snapshot: `official_source_snapshot.cu`
- Matching source SHA256: `b658cb1b5cbec46c9a6b6d8c4faa204f1406529a842b8b8779e9239925cd1256`
- Runtime module name: `glm52_c40_official`, safe isolated compile cache `/root/.cache/glm52_rsi/cublas_grouped_c40_official`.
- Actual ELF snapshot `pristine/glm52_c40_official.so`, SHA256 `32578f96874bcaf11f044ffb0a53a4a2952615ff3f5d04498f982d2e2e72fca7`.
- Precise build commands are frozen in `pristine/build.ninja`: sm_120, `-DUSE_CUBLAS_GROUPED`, C++17 / optimization O3, `-lcublas`, checked third_party/CUTLASS paths. `ninja` no-work confirms the native module remains the same formal `glm52_cublas_grouped.cu` input.
- Evidence exact original checker log `output/check.log`, with 54 cases (`6 shapes x seeds42/123/456 x nominal/small_hidden/large_hidden`) PASS. Path's extra Python-line instrumentation does not change any comparison or reference values. Exact raw benchmark log `output/benchmark.log`, score 0.0890.

Recommended restoration commands with explicit GPU5:
```bash
cd /home/redacted1/p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/problems-rtxpro6000/01_glm52_fused_moe
CUDA_VISIBLE_DEVICES=GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b PYTHONDONTWRITEBYTECODE=1 python3 -u check.py
CUDA_VISIBLE_DEVICES=GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b PYTHONDONTWRITEBYTECODE=1 python3 -u benchmark.py
```
The required original checker/benchmark is byte-for-byte unchanged on disk. If an interruption affects the *initialization* fallback and not the candidate kernel, a progress-only wrapper may still call the identical `check.py` in the problem directory, but alter neither its logic/reference nor tolerance. No new benchmarking was performed during capacity preservation.

This is evidence-preserving retention and does not count as an optimization iteration: C40 ordinary-copy C18 remains current high score below >0.1440, and no C44 is created.

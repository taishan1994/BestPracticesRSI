# Verified R45 query-fill outcome

Child SHA is exactly **6d4e1a9f90c66dbfd3e3134ff3fcce3657ef3d5b7c83a533868a29d0440c7d13**. It changes ONLY the D64 duplicate-private-query B init loop. Last stable R44 (already full original canonical PASS, D64 tensor + D128 complete full-D scalar) remains ancestor. The basis:

- incoming raw selected key rows in each full selected block strideD throughput continue into **all D16 chunks**; each chosen physical key has its own **complete64D q·K dot formed first** before this private q row m/denom and each V‑dim own normalized weighted accumulations. Nothing allows cross-key incomplete‑D joining or global shared normalizer. D128 still **full 128D** scalar packed per selected entity, never half‑D or missing embedding chunk.

- qdup exactly repeats the **one current private** query over both halves of the 32 lanes. Old: for part0/16/32/48, every col=0..15 is repeated on only half warps; new map `[part=(jc>>4)*16,col=jc&15]` ensures `jc=part+col` ⇒ **address `(part*16+col*16+d)=jc*16+d` and identical `q[part+d]` values**. All four key dims per each of the 16 chunk-copied Q fragments are preserved. WMMA still only on genuinely selected**full 64 valid** physical-key chunks, and other conditionally partial last64 blocks use full-D scalar per entity. No future token read/mean/rank/weight state replacement and no semasiological causal change.

- Code and collisions were validated before any wider benchmark through original five differential cases (S1, S65, S127, D128/S129, S513) all zero invalid, terminal `R4_SMOKE_PASS`. Den‑first private stable-softmax same remains. `S65` historical wrong Qdup-transpose probe had failed and provided exact mapping aftermath; this new row-dispatched exact identical memory pass is distinct because physical content remains as validated R44.

## Whole native proper timing and authentic full canonical

Original untouched benchmark public fixed shapes, original seed2026, ten warm-ups, 15 CUDA events per shape taking median, with 128MiB L2 flush before each invocation. Not a single-shaped measurement or `peak_fraction`. Adjacent R44/R45/R44 raw log variant_end map median six forms:

  before R44: 1.300085663896379 ms
  R45 child:  **1.296199132792083 ms**
  closing R44: 1.3002470345513795 ms

CPU geometric mean of six postprocessed event medians, exactly same6 shapes; parent control arithmetic mean 1.300166349223879 ms; ratio 1.0030606535149045, i.e. roughly 0.3051% lower whole six latency, modest but reproducible across both parent observations. Independent high‑clock selected NVML SM medians first/child/last are2317/2317/2325MHz; power119.76/124.79/118.8W. Clock policy did not change; raw ramp/idle rows preserved and no per‑trial‑clock invariant asserted. No other GPU use, fake other-model trace or cross-person profile reuse.

Exact same balanced‑copy child source is frozen from **original public temporary scorer** `/runs/r45/canonical-check/scorer/solution.py`. Wrapper first checked R45 scorer against6d4e..., current **unmodified public original** to known root original hash, then properly backed up old original (dirname present already), copied correct SHA 6d4e into real original problem directory and compared again. Only then checked unmodified **original `check.py` from actual original problem context** (NOT copied to nested helper wrong root). Final actual:

```
cuda_language: ok framework=cuda_wmma evidence=global_kernel,wmma
PASS
```

`process_exit=0` real saved rc. Public old original restored and hash independently checked on host to correct 182fba58009c9a70a1be87eeefe4e371eb32bbbb1848fbc9f8ff2354de4f5e2f. `cuda_language.json` is `ok true`, `framework=cuda_wmma`, recognized `global_kernel,wmma`, empty `forbidden_hits`; not repurposed inherited raw-c-parser state. Root pytest tests five actual passes measure repo source-root/digest guard not substituting GPU correctness.

## Conclusion and boundary

R45 balanced 32‑lane **bit‑identical B‑fragment fill** yields small verified improvement 0.3051%, valid for all original six via exact-source canonical full test. It is legal scheduling shortening of half-idle warp loop, **complete selected key dtype product→normal state unchanged** and per V‑D weights independently computed. **It is neither flattening different selected-key D-norm nor an automatic external first pass. The strict full original six-shape native median geometric mean <0.072ms remains far from achieved.** Advance this as new legal parent yet continue real optimizing.

# R061 / H34 paired whole-forward timing gate (preregistered, conditional)

This document does **not** claim the H33 numeric gate has passed. No timing process
may start until `unit-result-v1.json` exists with `status=passed`, every declared
reference-matched output passes, and the contained driver/source/object hashes match.

H34 is a separate investigation from R060's unavailable DRAM counters. It tests the
frozen N192 object against the unchanged C010 object; no lower register count, shared
storage size, compile success, host mapping or logical memory formula is a performance
measurement.

## Protocol fixed before any timing sample

- Physical GPU UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`, one visible CUDA device,
  same loaded driver/CUDA/torch and retained single-architecture SM120 objects. Assert
  source, `.o` and `.so` identities independently for both implementations.
- Official shapes, in their existing order, are `[4096,4127,1,8192,512,1000]`, all with
  E=256, top_k=8, n_shared=1, H=4096, I=2048. BF16 data/weights/output, full K and FP32
  accumulation remain unchanged. No new T=1 shortcut. Padding is not real token work.
- Build the two real models from identical own-parameter state. Weight-only packing and
  workspace creation must be called before warmup and every timed call; `_packed_key`
  invalidation remains intact. There is no output cache or route-cache termination.
- For each shape, generate inputs using the unchanged official `reference.get_inputs`
  and seed 2026. Check one complete output per implementation for shape/dtype/finitude
  before timing. This is not an additional reference-correctness or official run.
- Each implementation in each round gets 10 warmup calls, a synchronization, then 15
  CUDA-event measurements. Every sample is preceded by a 128 MiB write flush and a
  synchronization; record end event and synchronize before querying elapsed time. The
  same official stream/default-stream async work is included, as in `timing.time_fn`.
- Five whole rounds per shape; order is C010,N192 on even rounds and N192,C010 on odd
  rounds. Collect nvidia-sm and memory clocks by physical device 6 immediately before
  and after each round. A changed/missing clock observation makes that round invalid;
  retain all 15 samples from both implementations and the raw clock/error record. Do
  not retry such a round or choose a different timing window.
- At least three same-clock rounds are required in every shape. Within valid rounds,
  calculate each implementation's median, take the six-order median of the five
  per-round medians, then the geometric mean of the six candidate/C010 ratios. This
  is an A/B diagnostic ratio, **not** an official peak_fraction.

## Decision fixed before observing results

1. Any source/device mismatch, nonfinite output, launch error or unavailable measured
   timing process is failure; retain its partial record, never relabel as a score.
2. Six-shape diagnostic ratio <= **0.95** admits *only* the production/native54,
   memcheck and audit work on a separately copied candidate. It neither creates C011
   nor supplies an official score.
3. Ratio > **1.05** rejects N192 as a production candidate. No source adjustment or
   retiming is allowed within this H34 experiment merely to obtain a pass.
4. In `(0.95,1.05]` report inconclusive/insufficient, keep the retained prototype but do
   not promote it. Any genuinely new follow-up needs new frozen source and registration.
5. `knowledge_uses=[]`, no other model/website trace, no evaluator edits, no commit/push.

# R063 / H36 preregistration: C010 control for R062 memory-check staging

R062 did not provide a clean memcheck or an invalid-access diagnosis. Its frozen N192 object ran
one real forward, but the selected gather/hidden/down buffers remained entirely 0xFF-poisoned
and the tool returned exit 99 after a `Selective device code recompilation in progress` API
warning. Neither a kernel-skipping explanation nor an N192 epilogue root cause is established.
R035/R059/R061 timing and profiling results are unrelated to this control and will not be rerun.

## Question

What does the already independently validated C010 N128 object produce under the **same driver
conditions** as R062: required GPU UUID, application-only memcheck/error-exitcode 99, official
T=1/seed42 input distribution, GPU-generated weights from seed 2026, a separate real workspace
poisoned with 0xFF, full reference output, stage bits/finite counts, and unchanged checker?
Does it pass, show an invalid-access report, or reproduce the warning/poison/instrumentation
problem? This is one diagnostic control, not an official correctness or performance experiment.

## Fixed method and gates

1. Do not edit or compile any candidate source. Verify the frozen C010 source identities and
   exact retained `r027-c010-device-groups-lda/build-local` object/extension before import.
   C010 was previously validated under its own process/build, but this control does not inherit
   a new official score or take ownership of an unrelated object. It does not overwrite R027.
2. Set the required UUID via `run_logged.py --env` before Python or CUDA initialization. Execute
   `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck --error-exitcode=99` directly on
   the application driver. No hardware counter profiling, all-process tracing or timing repeat.
3. Use the official `reference.get_inputs()` at T=1 with seed42. Initialize models on GPU after
   seed 2026 and copy `ref.state_dict()` into C010 with strict `load_state_dict`; preserve the
   initial CUDA RNG state hash. The same driver initialization sequence and separate poisoned
   workspace as R062 are used. Real weight packing and one real C010 forward are retained.
4. Interpret returned XG/hidden/down using the actual C010 layout: [9,4096], [9,2048], [9,4096].
   Save raw little-endian BF16 bit-pattern files, finite/NaN/Inf counts and nonfinite samples.
   Directly compare returned gathered XG with nine repeats of the real input token. That is an
   actual buffer equality check, not a logical-byte or kernel-launch inference.
5. Run the full unchanged reference and official nominal `check_correctness` independently.
   Preserve every tool warning, exception and invalid round. A sanitizer warning/error-exit code
   is retained and not called clean memcheck. No source repair is inferred from finite values.
6. Only this **one C010 control forward** is admitted. There is no N192 repeat, no paired timing,
   no native54, nine audits, official benchmark, candidate creation or C011. `knowledge_uses=[]`.

## Decision limits

If C010 matches its reference and writes real gathered rows with a clean raw memcheck, the same
instrumentation conditions are usable; the N192 discrepancy remains to be isolated without
claiming which tile/epilogue mechanism caused it. If C010 also has poisoned untouched values,
invalid tool diagnostics or bad outputs, treat that as a control/instrumentation issue first,
not confirmation of an N192-specific repair. No retiming or resampling is permitted to seek a
preferred outcome. Official trajectory remains C001=0.0908, C004=0.0939, C008=0.0953,
C010=0.0967, SHA256 `e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793`.
No other model/website trace, evaluator edit, object overwrite, commit or push.

# R070 preregistration: independent N64 memory-safety gate

## Starting evidence

R069 registered the unchanged N64 SO passing full native54 (including T=8192) plus nine
independent route/state checks: 63 true N64 forwards, zero timing and no official result.
R069 manifest SHA256 is `eeaa5222e32be3c0858c39adb6c9b623e7a98d7c4f73b7413d02448feba2a634`.
This round addresses only the N64 memory-safety gap. No N192 sanitizer, rerun or repair.
C010's previous clean diagnostic is a workflow reference only, never N64 evidence.

## Exact object and method

Use direct `importlib` loading of `glm52_moe_n64_prototype.so` to avoid host JIT locks,
just as R063's reviewed C010 staging procedure did. Verify the object and SO before every
important boundary. SO SHA256 must remain
`7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c`; object SHA256 must
remain `92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e`.
Use genuine full BF16 parameter tensors from the unchanged reference Model as a parameter
container, real `pack_weights`, true official per-T input generation and explicit poisoned
caller-owned workspace. Execute direct SO `forward` at full H=4096, I=2048, E=256, top-k=8
and one shared expert, not a smaller algebra or copied result.

Each case uses seed 42, initially poison workspace bytes with 0xFF, call the real forward
once and synchronize before asserting an actual BF16 [T,4096] fresh finite output. Planned
one-shot cases are **T=1, 63, 64, 65, 127, 128, 129, 8192**, covering the N64 boundary,
adjacent tails/128 boundary, one-token nine-real-work-row specialization condition and
largest official T. Their purpose is memory checking, not another numerical rejection retry.
No claimed native correctness replacement: that was already established in R069.

Run the driver under `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck
--error-exitcode=99`, through `run_logged.py --env CUDA_VISIBLE_DEVICES=<fixed UUID>`.
Ordinal 0 must match that physical GPU, SM120 with 188 SMs. No event timing, timing loop,
benchmark, counter collection or official evaluation. Launcher/tool wall duration is not
a kernel performance measurement.

Success requires all eight actual forwards completed, finite output assertions passed,
tool process exit 0, exact raw `ERROR SUMMARY: 0 errors`, no invalid-access diagnostics,
and unchanged source/object/trajectory hashes. Any failure or incomplete log stops this
line and requires honest preservation, not repetition for a better result. A clean result
still does not measure performance, create C011 or prove superiority to C010. Timing remains
separate and unperformed. `knowledge_uses=[]`; local source/previous staging pattern is not
another model's website optimization trace.

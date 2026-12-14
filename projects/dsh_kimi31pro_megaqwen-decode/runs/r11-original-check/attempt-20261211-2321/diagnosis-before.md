# R11 raw CUDA mapping verification — before numerical result

Time: 2026-12-11T23:19+08:00. Candidate ownership: local `kernels/megaqwen_decode/candidates/r11` only.

## Bottleneck evidence

The supplied local R11 source includes a dual-Q half-warp attention mapper. The immediate gate is original numerical agreement, not a tentative speed comparison. No profiler was requested or taken.

## Five-direction review before execution

- **Scheduling:** Original launch and balanced partition control flow must remain unchanged; R9's short/long partition branches are retained.
- **Compute:** Each half-warp reduces only its 16 matching lanes, then xor16 exchanges scores; no half-warp mixing is allowed.
- **Memory:** K needs 16-byte per-lane `uint4` at `p*128+(lane&15)*8`; V independently needs 8-byte `uint2` at `p*128+lane*4`.
- **Communication:** Score exchange stays within each 32-lane warp; no cross-warp synchronization is changed.
- **Overlap:** No overlap behavior is altered or profiled in this check.

## Hypothesis and falsification

The current mapper already implements the supplied independent V offset. If the original full `check.py` fails, the actual maximum difference and case will identify whether this mapper needs a smallest targeted repair. If it passes, no mapper edit is justified. All weights, RMSNorm/RoPE, BF16 output steps, cache handling and partition counts are left unchanged.

The complete sequential original check and all benchmark shapes run only under the shared GPU5 mutex after zero foreign compute owners are observed; any owner at launch is a hard stop, not a concurrent timing measurement.

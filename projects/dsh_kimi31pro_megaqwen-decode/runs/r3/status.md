# R3 validation and initial performance disposition

## Passed math and setup (GPU5)

After repairing V projected-row indexing (negative indices in the old implementation), partitioning the global RMS reduction, and fixing the local-softmax merge expression, the exact source below passed the original, unmodified `check.py`.

- `solution_coop.py`: `a3baad898b0ef7091db0901d9b022bb1c7bfb6ab6c7de709d4ae940b09c60138`
- `cooperative_step.cu`: `f25dd31e80792923044c108d33d17feab007052e1f3a67c54017d67aed488493`
- GPU5 UUID: `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`
- Actual hardware probe: cooperative supported, 188 SMs, selected 64 blocks, 3 blocks/SM reported.
- `cuda_language: ok framework=cuda_raw;` then `PASS`.

## In-run screening, not a leaderboard or confirmed score

Under the same independent five-trial, fresh legal prefill, timed-decode protocol locally run as `candidate-independent-screen-20261211`:

| ctx | R0 tok/s | R2 tok/s | R3 cooperative tok/s |
| ---: | ---: | ---: | ---: |
| 2048 | 1369.375 | 2514.424 | 905.448 |
| 8192 | 441.098 | 2203.821 | 329.967 |

R3 does not win at 2k; it is not promoted as a performance improvement. This first screen only says that its one cooperative four-layer step is slower than the already-valid R0 and the shared-GQA/single-split R2 in the measured window. A full response must not convert R3's PASS into a speedup assertion.

Use R2 as the performance candidate for additional full-shape measurements, with source-specific A/A calibration and clock/power window checks. R0 full original baseline has completed with 128k ctx at 30.929 tok/s and peak_fraction 0.0044 overall; it is not a claimed solution top rank.

No other model owned traces/solutions were read or used.

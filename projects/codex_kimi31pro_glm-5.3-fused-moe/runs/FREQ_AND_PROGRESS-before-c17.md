# Active optimization status

- The full original baseline benchmark suite remains valid. Best confirmed full score so far is 0.0611, below the 0.1440 target, and further optimization remains necessary.
- Decode is now the dominant weakness: existing backend approximately 0.54ms, routed metadata about 0.15ms.
- C09 experimental custom decode kernel correctly performed shared + all 8 routed MLPs against a nonzero std=0.02 oracle (max_abs_diff 0.015625, 0 bad elements) for one randomized T=1 sample. Its median CUDA event time was 1.939ms, so it is **not** recommended.
- That result is only a quick numerical screen, not full official correctness. No submission or completed optimization claim derives from it.
- Next optimization target is efficient coalesced weight streaming with less serialization, ideally tensor-core based small-N GEMM, or a layout with repeated tokens in each expert.
- Clock locking on GPU5 could not be obtained (NVML/CLI NoPermission). Idle SM frequency 180MHz is not the figure used for scoring. We retain actual temperature and clocks for performance samples and do not claim locked-frequency comparative proof.

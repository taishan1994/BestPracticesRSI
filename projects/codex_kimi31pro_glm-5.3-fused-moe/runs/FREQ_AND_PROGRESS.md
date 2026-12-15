# Active optimization status

- C15 has real official full-matrix PASS and full original benchmark result 0.0694 (T4096 13.993504, T4127 14.157952, T1 0.793440, T8192 24.771551, T512 9.288896, T1000 9.697984 ms). This was later superseded by C17 and C18; it is not the current best.
- C15 replaces the per-large-expert CUTLASS launches with one grouped launch for all large N problems and another for all small N problems. Formal source is `glm52_batched_ctas.cu`, SHA-256 `297bfcb20dc31a0c165c02f583140873f2b8c928ade764ff8c035bcb64d9034f`.
- C17 has now formal full-check PASS and score 0.0743. Its official six-shape latencies are [14.021792,14.180960,0.541952,24.841024,9.095296,9.535168] ms, improving over C15 primarily for T1/T512/T1000. C17 source hash is `85b92c95c88330da04abb29ecefdda8700453b83ba1fd3c803250dce51c67c72`; it is the current full-confirmed best, still below 0.1440.
- C18 cuBLAS grouped GEMM formal checker PASS and score **0.0837**, currently the best confirmed score. Six-shape ms [11.578144,11.488096,0.556992,17.871361,9.111808,9.457472], relative parent score ratio ~1.1269. Source SHA `946756755dfa9c8471c51d1685444997f2d725caa006e8f4fd5508a5182fa9f8`. Formal snapshot in `runs/c18_cublas_grouped/official_source_snapshot.cu` and `official-solution.py`.
- C21 wide-warps screens are bitwise equal to C17 across T=[1,512,1024,2048,4096,8192] and all measured shapes are faster (T1 0.59085->0.40755ms; T512 9.14122->8.95488ms; T8192 24.576->24.157ms). Its complete original gate has finished with 0.0741, below C18; it does not replace C18.
- C20 inherits host-plan across two cuBLAS stages but its same-process native differences are <0.5%; it is a simpler cleaned implementation rather than a separately accepted speedup.
- Decode remains an important weakness; C17 demonstrates that repeated `count_cpu[e].item()` preparation was part of its overhead. Routed metadata remains a separate cost.
- C09 experimental custom decode kernel correctly performed shared + all 8 routed MLPs against a nonzero std=0.02 oracle (max_abs_diff 0.015625, 0 bad elements) for one randomized T=1 sample. Its median CUDA event time was 1.939ms, so it is **not** recommended.
- That result is only a quick numerical screen, not full official correctness. No submission or completed optimization claim derives from it.
- Next optimization target is efficient coalesced weight streaming with less serialization, ideally tensor-core based small-N GEMM, or a layout with repeated tokens in each expert.
- Clock locking on GPU5 could not be obtained (NVML/CLI NoPermission). Idle SM frequency 180MHz is not the figure used for scoring. We retain actual temperature and clocks for performance samples and do not claim locked-frequency comparative proof.

- Early C18 had broken test oracle dimensions and uninitialized n[i]/duplicate rows; these failures were fixed and the main C18 now has official PASS+0.0837. The earlier form was not accepted; no claim is made for these invalid versions.


## Current resumption status

C18 remains the official best at 0.0837 and its official source hash and cached build directory were rechecked unchanged. C39 repaired short-row accumulator store bounds, K-tile synchronization, warp-independent output ownership and host pointer arithmetic overflowing at expert >=128. Its full G256 matrix numeric cases passed, but 256x16x4096x4096 took 16.878592ms and K2048 took 8.411136ms, so it was not promoted and has no official six-shape score.

C40 T=1-native screening expands the down stage from 9 CTA to 512x9 CTA. Regular and duplicate expert routes satisfy C18 numeric tolerance. With 10 warmups / 15 events / 128MiB L2 flush, native T1 times are 0.429664→0.374528ms regular and 0.176192→0.138304ms concentrated. This is only T1 screening, not an official score. The mixed wrapper and full original gates remain pending.

Target strictly >0.1440 has not been met. Locking GPU5 clocks remains unavailable; do not claim locked-frequency comparison or use other GPUs for pairwise evidence.


## C40 newly confirmed official best

C40 has original full checker PASS and original six-shape peak_fraction **0.0890**, replacing C18 (0.0837) as best. Raw official latencies (T=[4096,4127,1,8192,512,1000]) are [11.482528,11.502496,0.379328,18.287169,9.098848,9.465376] ms. Latency ratios relative C18 are [1.008327,0.998748,1.468365,0.977262,1.001424,0.999165]. Original source SHA is b658cb1b5cbec46c9a6b6d8c4faa204f1406529a842b8b8779e9239925cd1256. The T>1 path remains C18 cuBLAS, only T1 changes by expanding all nine slot down computations to a 512x9 grid; all eight top routes and shared execute. T1 accounts for most of the 6.33% increase in **printed** total geometric means, others have small unlocked-clock variation, so do not call all shapes faster. The target >0.1440 remains unmet. Evidence under runs/c40_decode_vector/output and source.snapshot include original checker output and benchmark. Earlier uninitialized starts and accidental recheck are retained separately as incomplete, not numerical failures. Not locked-frequency.


C41 Lt-grouped never obtained usable output for the current micro prototype (`NOT_SUPPORTED` across several grouped layouts) and is closed as capability-incomplete, not a performance win. C42 parent-control fixed initial-stream dependency issues. First-call separated route GEMM paths now match C18 bitwise for tested shapes/splits, but split2 small shapes and T4096 have overhead, while T8192 gains remain around noise. Do not upgrade; C40 remains the best 0.0890. C41/C42 not in official trajectory.


C43 final screen: actual native full-MoE output bitwise-equal to the C18 control for all compared cases (T=512/1000/2048/4096/8192). Timings were largely worse, including 17.712352 vs 147.981476 ms at T8192; reject and preserve C40 as official best 0.0890. This is not a full official CHECK/BENCH run, and highest reached ID is C43 not a third admitted extension.

# GPU7 hardware acceptance — KernelBench CUDA NSA

- Node: `node-a` ([private-host]), load window 2026-12-11T04:17:55Z–04:19:55Z.
- Physical GPU: index 7, UUID `GPU-4182728cbe9e` → exact host value `GPU-41827f44-8b72-f5f4-5750-84337c9fcb73`.
- Identified SKU: NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs, 97887MiB, maxSM 2430MHz, power cap600W; PCIe maximum Gen5 x16. CPU XeonGold6530 NUMA node1 affinity 32–63,96–127.
- Software: NVIDIA PyTorch26.03 image PyTorch2.11/CUDA13.2, host driver615.71.09. Declared deck comparisons are from [upstream config](../../upstream/kernelbench/benchmarks/cuda/src/hardware/rtx_pro_6000.py): GDDR7 DRAM1800GB/s and dense BF16500TFLOP/s. Different usages (sparse tensor peak, no TensorCore dense GEMM) must not replace these denominators.

## Project-required measurements

| Test | Repetitions and measurement | Declared reference | Assessment |
| --- | --- | --- | --- |
| Device and VRAM | 1 GPU of assigned UUID,97887MiB,compute-PID host guard | same RTX_PRO_6000 mapping | Pass identity for this single GPU task |
| Local D2D copy,512MiB,100 operations,3 repeats of 3 sizes | 9 samples1462.174–1462.888GB/s,median1462.751,read+write traffic | DRAM1800GB/s | 81.26%; measured below headline GDDR7 statement, covered all actual project shapes that fit on the device |
| BF16 dense GEMM | matrix2048/4096/8192,100 iterations,3 separate repeats at each size, median396–400 as raw summaries; overall median398.499TFLOP/s,max401.099 | dense BF16500TFLOP/s | 79.70% declared dense. Actual measured repeated workloads, no sparsity conversion. |
| FP16 dense | 9 repetitions,median388.388TFLOP/s | dense FP16500TFLOP/s | 77.68% declared dense |
| FP32 dense | TF32 off,9 repetitions,median73.756TFLOP/s | deck FP32SIMT125TFLOP/s | 59.00% declared non-TC baseline; not a tensor-core score |
| PCIeH2D | 512MiB repeats,median55.510GB/s | Gen5 x16 ~63GB/s theoretical one-way | Measured connection usable; some H2D spread48.6–55.5 needs noting, but there is no timed input copy in scorer |
| PCIeD2H | same protocol,median57.285GB/s | same | As above; output pre-copy not timed scored |
| Frequency/NUMA isolation | load SM service physicalGPU7 frequent2422MHz/member12481MHz; actual run host PID groups pre/post; NUMA affinity host above | no root frequency change | Controlled by sampling,not claimed locked. Need per-run windows for actual candidates |
| ECC/remap/Fabric | Only task-relevant GPU inventory snapshot; no altering ECC | inherited host setup | Not a network task. P2P/NCCL/IB all not applicable single GPU |

- Host UUID mapping and compute list before acceptance showed other cards'vLLMworkers,but no ownedGPU7 pid. None stopped or otherwise altered.
- PcielinkshowsGen1whileP8underemptydevice,Gen5 afterload resets scientifically?inraw GPUstatus loadJSON preciselyreturn5. Keep evidence.
- Temperature final68C,power229.66W,SM2422MHz,memory12481MHz. root locknot used,clock cap unchanged;maxCannot represent actual.
- Some GPU readings transiently 100%whenmemory0andcuda successful:can'treject bymeanese. Foreign UUID-specific process and PID requirement governs. Container paths selectphysical7butreportindex0. anyguard remains host index7.
- Prior partial runstopwere caused by utilisationcheck not bad hardware;all completed9 metrics series successfully arewritten `repeats.sh`,`load-*.json`,`summary.json`. Reportdoesn't inventsteady_timestampsperline union telemetry but sourcedistinctwindow topologies.

## Evidence and verdict

Original raw inventory and JSONloader workloads belong to this directory;telem is [data formative? ultimately path stated]. Retain failure ofattemptedprofiler `ncu` permission and substitute event timing independently withinselectedsoftmax phases.

**ProjectGPUacceptance conclusion:pass for this limitedsingle-GPU offline NSA task.** This is not a whole cluster acceptance claim, not tensor peak guarantee, not a lock-certificate. Hardware frequency consistency for individual benchmark andA/B windows is a separate per-run gate.

# R071 five-axis diagnostic supplement

This supplements the completed R071 diagnosis without changing its manifest, timing protocol,
clock admission or measured values.

1. **Scheduling / launch / occupancy.** The paired tool actually ran the original C010 and N64
   wrappers with five interleaved AB/BA rounds per fixed T. No per-kernel phase timeline, CTA/SM
   occupancy or achieved-active-occupancy measurement was taken. Threadblock-N=64 versus 128 is
   the source-level change; theoretical tile padding is not substituted for dynamic scheduling
   measurements. The one observed local T=1 advantage is mixed across rounds and is not a
   scheduling explanation.

2. **Computation / tensor operations.** Full routed W1/W2, shared expert, eight route slots
   per token, BF16 data and FP32 accumulation remain in the hash-bound kernels. R068's static
   resource/SASS evidence is not dynamic tensor throughput. Nominal six-shape checks passed for
   both models in this local fixture, while native54/route-state and eight-case direct-SO memcheck
   remain separate R069/R070 results. No W1/W2/routing time split, achieved tensor rate, official
   FLOP rate or official peak_fraction was measured here. The sufficiently admitted local
   slowdowns at T=4127/512/1000 and mixed T=1 behavior do not identify a computational root cause.

3. **Memory.** Every sampled model call was preceded by the original 128 MiB flush write and
   synchronization. That protocol action is measured evidence, not an L2-hit-rate or bandwidth
   measurement. N64's potential reduced low-N padding versus additional tiles/weight reloads
   remains an explanation to test, not a measured memory cause. No actual DRAM bandwidth,
   L2 hit rate, stall attribution or byte-derived performance claim is made.

4. **Communication.** This is a single-GPU fused MoE kernel execution. No distributed or
   inter-GPU communication, all-to-all or communication optimization is applicable in this
   diagnostic. Host clock queries and synchronization are the original comparison's measurement
   brackets; they are not communication-free timing certification.

5. **Overlap.** The original comparison evaluated one model forward per CUDA-event interval,
   alternating the AB/BA order. No concurrent multi-stream, multi-GPU or overlap phase was
   introduced or measured. Any overlap within compiled kernels is not inferred from static source,
   kernel counts or launch boundaries.

**Unresolved next diagnostic:** obtain an independently authorized, same-input, phase/kernel
attribution for this project's own C010 and N64 runs before inventing another tile or architecture
change. R071 has not executed such a profile, appended timing rounds, run the official benchmark,
created C011 or executed N192. Public official best remains C010 0.0967; the 0.1440 and 0.1500
thresholds are not achieved.

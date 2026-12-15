# C58: correct M slicing but no whole-MoE promotion

`msplit_work.cu` tested two independent real BF16 expert matrices at K=4096
with the original T/N cuBLAS grouped mapping. All numeric outputs were
bitwise-equal to C50. Standalone big-GEMM subcalls were faster: at rows
(386,512), cap128 took 0.187104 ms versus 0.222784 ms for two bare calls.
This is only a microbenchmark, not a fused MoE score or accepted speedup.

`variant.cu` (SHA `4fd9276ae706502471541e21d26bc210b7d23b7623e3fd75c8221c682977d241`)
expands each real expert's rows into M descriptors with the same B, K and
disjoint C ranges. Initial `cap*2` misuse was stopped before producing any
result; final source uses `min(cap, rows-off)`. Dynamic pointer storage
avoids overlap between outstanding descriptor batches.

All full-real-routing T512/4096/8192 comparisons (caps 0, 64, 128) and repeat
requests were bitwise-equal. Timings in milliseconds:
- T512 parent 8.907616, cap0 8.910912, cap64 8.908672, cap128 8.908128;
- T4096 parent 11.157664, cap0 11.158368, cap64 11.152928, cap128 11.159520;
- T8192 parent 16.883648, cap0 16.800545, cap64 16.912704, cap128 16.908192.

M slicing did not consistently improve the actual whole-MoE runtime, and T8192
regressed. It cannot be promoted or be called a new formal score. No original
54-case or six-shape score was collected for this rejected candidate. C50
0.0897 remains official baseline; >0.1440 is still unmet. Exact logs are
`m-slice-armand.log` and `quick-ab.log`.

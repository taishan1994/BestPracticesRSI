# C46 falsification result

The proposed packed storage `[N/16,K/16,16(k),16(n)]` and WMMA loader with
`ld=16` disagree on all 128 features in row zero. The zero-weight feature
returns nonzero. The natural-path control returns zero there and matches the
original-value sum on all ordinary-range tested features.

The same run also identifies dropped `row` in the CUDA output offset. Hence
both the packed-read contract and the write-back contract need correction.
No scheduling or timing inference is justified. Restrict further investigation
to this exact numerical gate before any additional shape or end-to-end work.

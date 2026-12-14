# Final full-union R31 stage evidence and timing disposition

File: kernels/deepseek_nsa/candidates/r31-row-corrected/solution.py
SHA256: 53bb3f10af5b5f266506bb1ade0bc66e2a64ba974b7efdd47a8f8ff919f14434
Parent attempted: R23 e1bb01b298e1c687b8066307671c9129223527f948c4efc97c8d37c531cf0b31.

Normal `nsa` debug pointer null. Separate diagnostic only: runs/r31debug/final_stage_probe.py SHA 533130d81eed954c728673cb7d4b211bd91c244d79dcc827fb54a3bac5b6d0d3. It calls the same mean/select/attend kernels at S1,D64 with ordinary debug float pointer and returns stage tensor.

## Actual S1 stage readout on GPU7
QK scalar all64 = -4.202600479125977, candidate WMMA = -4.202600479125977 (zero error before softmax).
Union lo = 1; query0 selected bit lo = 1. First actual query t=0 selects current block and includes j=0 only under its causal j<=t.
blockMax[0] = score after scale = -0.5253250598907471; blockDen[0]=1; P0=1; padding P row1=0.
PV output channels 0..7 exactly literal V0 values:
[0.00136566162109375, -0.890625, -0.1689453125, 2.203125, -0.314453125, -1.375, 0.29296875, -0.60546875].
Even/odd owner raw state = [acc0_even=0.00136566162109375, acc0_odd=-0.890625, den_even=1, den_odd=1].
Returned output finite, maxerr=0 and all64 bytes equal public reference.

## Direct selection/local differential
extra S257/D64, S321/D64 and S257/D128 steered a late query's vector so its real top8 preferred early blocks.
full-union returned finite, zero tolerance bad. maxima [0.00390625, 0.0078125, 0.0078125] respective and query-last difference [0.0,0.0,0.000030517578125].

No alias selection physical j union or query-scoped normalization shortcuts. Each qr author independently decodes selected bit using `b<64?lo>>b:hi>>(b-64)` and valid first start. Full D QK completes before its own selected-branch P. Local complement uses t-63, never grants a different q unauthorized key. Every true key runs exactly once per allowed block through max/P/V. private cumulative stats use blockMax/blockDenom independent from block accumulator channel parity.

The prior af212e89 lane0-only intermediate is not the final full-union candidate and must not be promoted or used as evidence of complete row union in larger S/Shaped topN divergence. Its measured 1.381904ms is not attributed to current full-union source.

# R8 scalar→vector BF16 loads: no retained gain

Development comparison against R7 (`work/r7/paired.json` downloaded as
`runs/r8/paired.json`) uses three same-clock pairs for both shapes, with actual
SM/MEM=2422/12481 MHz and the same reference weights and `time_fn` protocol.

## T=1

- R7: 0.610144, 0.610112, 0.619584 ms
- R8: 0.605632, 0.624064, 0.606656 ms
- pair speedups: 1.00745, 0.97764, 1.02131

## T=512

- R7: 9.633600, 9.627136, 9.642816 ms
- R8: 9.647552, 9.638400, 9.627840 ms
- pair speedups: 0.99855, 0.99883, 1.00156

The differential printed `DEVELOPMENT DIFFERENTIAL PASS` with max error 0.03125,
so the vectorization was functionally OK. But only the gate/up weights were
vectorized and it lacks a positive, reproducible full-forward gain. R8 is not
promoted and must not be described as a leaderboard improvement.

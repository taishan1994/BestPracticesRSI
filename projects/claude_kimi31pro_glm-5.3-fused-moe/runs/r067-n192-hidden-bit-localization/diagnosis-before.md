# R067 hypothesis: localize retained N192 hidden failure without another forward

R066 is closed and sealed. Its caller-owned bits establish 9/9 exact gathered rows but first-stage
hidden NaNs, Infs, and a sparse nonfinite/extreme subset over every row. Only the two tile declarations
N128->N192 differ from C010 (besides a module string). R066 aggregate 128-column blocks did not
localize which fragment/mapping region produces the unseen N192 values.

This CPU-only round reads the sealed R066 and R063 files and never initializes CUDA. It partitions
nonfinite and extreme-finite events by row, hidden-channel residue (modulo 8, 16, 64 and 128), and
M128 tile. It also compares bit-equality and moderate differences against the same-sample C010
control without claiming that control is an exact W1 oracle. A structured residue pattern can justify
a later minimal contract probe; a flat pattern cannot by itself prove compiler, MMA fragment or
iterator failure. No source or binary modification, sanitizer, GPU forward or timing is admitted.
No official correctness/promotion/C011, old timing rerun, external model trace, commit or push.
`knowledge_uses=[]`.

Preserve the R066 manifest and all previously saved files byte-for-byte. Write a new standalone
result/report rather than rewriting or adding files to the sealed manifest.

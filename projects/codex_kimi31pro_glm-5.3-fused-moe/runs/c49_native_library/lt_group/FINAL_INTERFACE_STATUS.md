# Adjacent grouped API probes are not promoted

C49 had one validated pointer-array all-zero matmul with heuristic 7, then
an attempted shape-variable grouped API. The latter had multiple construction
bugs including host-versus-device array pointers. A later SIGSEGV in
`cublasLtMatrixLayoutSetAttribute` and gdb backtrace definitively identifies
my test descriptor construction as unfinished. No kernel numerical/perf proof
was claimed. These draft files are not an optimized candidate.

Do not refer to these as an actual grouped SM120 measurement or a hardware
impossibility. The working, independent dense profile proves nvjet_sm120 BF16
on M=16/386/8192. The next implemented direction is serial-existing C40 plus
shared native cross-stage stream overlap, with numerics and timing gates on
the true full MoE, not further experimental grouped ABI work.

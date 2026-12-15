# R064 launch-01: completed forward, host-only serialization interruption

The preregistered launcher `native-v1.log` contains both BEFORE and AFTER real-forward markers
and the launcher exit code is 1. The after-forward marker states that uninstrumented CUDA
synchronization completed. No timing call was made.

At result-dictionary assembly line 135, the new per-row XG comparison omitted `reshape(9,4096)`
on the saved flat workspace slice. PyTorch rejected `(36864,)` versus `(4096,)` broadcasting.
The exception is therefore a **host shape bug in result serialization**, after all four stage
files and reference bits were written; it is not a CUDA error or numeric evidence. It does not
provide the selected-row match count or official-check result because dictionary entry evaluation
raised before those subsequent lines ran.

The forward is not repeated. The original failed driver, launcher metadata/log and bit files are
retained. A CPU-only second-stage recovery will use the already-saved little-endian BF16 files,
unmodified reference/checker code and recorded init-RNG/input identifiers to assemble counts,
nine exact XG-row comparisons and nominal correctness. It performs zero CUDA calls/forwards.
The failed script cannot be represented as a completed diagnostic, and recovery cannot claim
R061's original-weight reproduction. No memcheck or memory-safety conclusion is possible here.

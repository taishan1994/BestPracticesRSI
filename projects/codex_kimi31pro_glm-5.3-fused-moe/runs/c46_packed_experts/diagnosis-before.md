# C46 five-way diagnosis

- Scheduling: not changed or measured in this reduced probe.
- Compute: intended WMMA BF16 tensor-core computation is not yet valid.
- Memory: preordering might reduce weight staging work, but only if every
  `[k,n]` load address agrees with the original raw BF16 feature/reduction
  value mapping.
- Communication / overlap: outside this intentionally single-stream probe.
- Falsification: all-ones input makes each result visible as a raw 64-weight
  sum. A zero-valued feature returning nonzero is enough to reject the endorsed
  packed-read equivalence, independent of concern about full-model accuracy.

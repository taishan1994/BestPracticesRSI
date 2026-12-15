# R060 source and profiling preparation ledger

This is a preparation ledger, not a candidate promotion or official result.

## N192 unexecuted source audit

`prepare-n192-v7.log` is a successful host-only audit. The successful helper is frozen as
`prepare-n192-v2-successful.py`, SHA256
`0558447d8c06b60dfbb1c6d1c909840991005ea51e821549f3446acd6f7107ba`.
It verifies the unchanged official/check/benchmark/reference files, the parent hashes,
the frozen copies, and complete source inversion. Only CUDA lines 31, 140 and 453 differ:
the two N128 threadblock/epilogue shape lines become N192, and line 453 is descriptive metadata.
There is no arithmetic, scheduling-policy, precision, weight-cache or workspace change.

- Prototype CUDA: `ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726`.
- Prototype solution: `e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b`.
- `source-audit-v2.json`: `d4a271e15f8ec086555794b94775b5a2c34bd70bc4c707ca6abb9945d6ba83e7`.
- Compile count and forward count for N192 are zero.

The CPU fragment enumeration covers the CUTLASS 2x2 / 2x3 warp grids, all 4x8
warp-level 16x8 instructions, and each lane's two rows and two columns. It finds 8192
and 12288 unique logical (row, paired hidden-column) positions for N128 and N192,
respectively; each pair contains two raw accumulator positions. This is only a
coverage sanity check against the local CUTLASS tile-iterator equations. It is **not**
a real GPU output test, launch check, object/resource measurement or timing result.

### Retained host preparation failures

| Log | Error and disposition |
| --- | --- |
| prepare-n192-v1.log | Generator expected two changed CUDA lines but metadata also changed line 453. Files were retained; no weakening of the whitelist. |
| prepare-n192-v2.log, prepare-n192-v3.log, prepare-n192-v4.log | Audit helper had an incorrect parent documentation literal. Corrected to the actual `pair-reducing SiLU grouped` text; no CUDA source change. |
| prepare-n192-v5.log | Initial CPU mapping enumerated incomplete instruction row/column groups. The mapping was corrected; this is not a GPU numeric failure. |
| prepare-n192-v6.log | An erroneous host assertion required every raw column, including the second element of a gate/up pair, to be even. Replaced with valid bounds checking plus complete accumulated-coordinate uniqueness and pair coverage. |
| prepare-n192-v7.log | Successful checks only; no forward or compiler claim. |

The exact last two failed helper revisions are retained as
`prepare-n192-v2-failed-mapping.py` and `prepare-n192-v2-failed-fragment-pair.py`.
Earlier v2 literal-debug executions share the retained failed logs; the working audit
helper was not yet frozen during those host-only edits. The initial generator and
prototype/frozen source files remain distinct and unchanged after their generation.

## C010 profiling preparation

The original driver SHA256 is
`2670ce6589c94581cfc5d47662967784c47f17c7859342a3b0db270ce14f5bd5`.
No partial/hash abbreviation is used for identity.

- `profile-v1.log`: installed Nsight rejected `--format` before CUDA import or a forward.
- `profile-v2.log`: supported metric CLI connected to the Python and `nvidia-smi`
  children, but after approximately 14 minutes had no profiled GEMM and no build result.
  The retained R027 `build-local` was unintentionally reused because the profiling driver
  selected that directory. Process inspection found a new SM120-only `nvcc` command,
  followed by an idle wrapping shell in `futex_wait_queue` with no active compiler child.
  The profiler explicitly supports `--target-processes all` as its default; it was
  connecting to child processes as observed. This is retained as a profiler/tool-chain
  failure, not a DRAM observation and not a rejection of the tile hypothesis.
- The task was terminated to resolve this stalled tool chain, not to seek a better timing
  window. Its logs and launcher metadata remain retained. No raw profiler metrics or
  driver-result JSON were produced by v1/v2.
- `build_c010_v1.py` selects a new build directory and does not touch R027 official-build.
  Its source hash is `e09c08b935d1f7dcd6a7cf914220372bcd78a2196f40b91eb17d8d5af7d37e40`.
- `profile_c010_v3.py` requires that prebuilt object and library, their hashes, and
  unchanged C010 sources before importing the extension. It selects application-only
  profiling. SHA256:
  `eeff71d541e225ff9a3b8cf3e12ee1f6ad50d415a72c1e86ddb97766a5591e77`.

The v2 interrupted-profile C010 build attempt partially regenerated files in R027
`build-local`; no R027 official-build object was touched. At interruption, the retained
local and official artifact identities, respectively, were:

| Artifact | Size (bytes) | SHA256 |
| --- | ---: | --- |
| build-local/moe_fused_silu.cuda.o | 4523960 | 3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f |
| build-local/glm52_moe_c010_device_groups_lda.so | 4242616 | 4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6 |
| official-build/moe_fused_silu.cuda.o | 1359096 | 577d11f4ed7ea7152abb8dc7f659e6304eaec7ceb4cfdd6bfcf7fc0cd90d3b2b |
| official-build/glm52_moe_c010_device_groups_lda.so | 1076000 | 62a2722d82b240d0a1489b26a44a1b3ec8fac2d0e43e7c6017386c38d154713a |

The local bytes were therefore not claimed unchanged. They are tooling byproducts, not
new C010 official validation. Neither original local C010 CUDA source nor its official
build source was modified. The independent fresh build is logged by
`build-c010-v1.log`; completion is required before profile v3 may launch.

No official six-shape run, native54, memcheck, nine audits, official score or candidate
has resulted from this source/profiling preparation. Official best remains C010 0.0967.
`knowledge_uses=[]` for R060; no other model's or website's optimization trace is used.

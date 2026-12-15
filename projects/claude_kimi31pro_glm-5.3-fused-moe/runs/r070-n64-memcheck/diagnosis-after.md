# R070 closeout: independent N64 direct-SO memcheck passes eight cases

## Actual result

The same hash-pinned N64 SO passed eight real direct-SO forward executions under
`compute-sanitizer --tool memcheck --error-exitcode=99`, at
**T=1, 63, 64, 65, 127, 128, 129, 8192**. Every returned BF16 [T,4096] output was finite,
every workspace was independently poisoned to 0xFF and retained through the fixture, and
raw output ends with `ERROR SUMMARY: 0 errors`. The outer launcher exit is 0, on fixed
physical GPU6 masked to ordinal 0, SM120/188 SM. The actual N64 driver SHA256 is
88aa5e8dc290cafecb36c47e09b25c19491868f4e48c7edebd8927c3d095e1ba. The SO remains
7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c.

The reference module supplied full genuine parameters and unchanged input generation only;
its forward was not executed. These eight cases are memory-safety/finite-output checks,
not eight new reference comparisons. Earlier native54 and nine Python-wrapper route/state
checks remain R069 evidence. Direct-SO memcheck is not misrepresented as a cache-wrapper
memcheck. No timing sample, official benchmark, score or candidate was produced.

## Retained invalid host attempt and correction

The v1 attempt completed one T=1 forward, then aborted before T=63 forward on an additional
`8*T` all-distinct expert-ID assertion. The unmodified reference CPU generator at T=63
actually has 213 unique integer IDs across 504 slots. Two CPU-only controls failed on the
same all-distinct premise; neither ran N64. The final persisted CPU control validated all
planned shapes and retained every original route, including repeats, at unchanged seed 42.
No IDs were filtered or deduplicated. The raw v1 sanitizer log (`1 error` with
`Target application returned an error`) is a host driver failure, not a proven N64 memory
fault or a claimed clean partial result. The v2 driver uses unchanged input tensors generated
on CPU and transferred to CUDA, exactly matching the native checker's transfer boundary.
The candidate source and compiled object never changed. This phase executed nine N64
forwards in total (one incomplete v1 attempt plus the complete new v2 fixture); no candidate
failure was retried for a favorable timing result.

## Five-direction boundary

Compute: R069 still supplies full numerical correctness; this round adds memory coverage of
64-token boundaries, adjacent tails and full T=8192 with real routing slots and shared expert.
Memory/layout: zero memcheck errors for the eight actual cases; no bandwidth, L2 or dynamic
occupancy measurement. Scheduling: TB_N=64 remains the sole candidate tile change, with no
inferred speedup or achieved occupancy claim. Overlap: no new streams or overlap mechanism.
Communication/ownership: caller workspaces were explicit, poisoned and retained; direct-SO
fixture does not establish cache-wrapper memory behavior beyond previously registered audits.

Memory-safety is a gate, not a performance result. Ranked per-shape matched-clock timing,
AB/BA and all-sample preservation would require a separately satisfied admission; none was
executed here. N191/N192 remains frozen and no N192 diagnostic was run. No C011 or trajectory
point was created. Official best remains 0.0967, not strictly above 0.1440 or 0.1500.
`knowledge_uses=[]`; no other-model/website optimization trace, evaluator modification,
commit or push.

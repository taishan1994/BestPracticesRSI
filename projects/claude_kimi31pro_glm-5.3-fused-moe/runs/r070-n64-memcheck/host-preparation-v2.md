# R070 v2 host-input correction (updated before driver v2 execution)

The v1 driver actually completed only T=1, then its **newly added**
`inputs[1].unique().numel() == 8*T` assertion stopped T=63 before any N64 forward.
The raw log has one real forward marker, one completion marker, then a Python assertion at
line 108. The launcher exit is 99 and sanitizer reports one error plus
`Target application returned an error`. This is not accepted evidence of an N64 memory
fault, nor a full memory-safety pass. The raw log and launcher are retained unchanged.

## Host control investigation and correction

The first CPU control rejected the all-distinct assumption at T=63 before writing its
planned JSON. A second control with an explicit `torch.device("cpu")` context printed
T=1 with CPU devices and eight unique integer IDs, then T=63 with CPU devices but **213
unique IDs across 504 slots**, and stopped on its extra all-distinct assertion. These
failed host controls were not candidate executions. The persisted `prepare_input_control_v1.py`
retains their scope and performs an explicit-CPU control over all eight T values, without
requiring distinct experts. It will print/store the actual unique counts, shapes, dtypes,
route bounds and rank eight for the unmodified inputs. One deterministic seed (42) is kept;
there is no filtering, expert deduplication, resampling, or comparison/result caching.

The driver's additional distinct-ID assumption was wrong: `get_inputs()` is not specified to
produce all-distinct IDs, and the checker does not require that extra property. N64 memory
validation must retain the resulting route IDs, including repeats. The reference semantics
apply eight routed slots plus one shared expert; this round does not convert duplicates into
unique-expert arithmetic or claim T=63 was part of official native54. Existing duplicate
route audits and R069 remain separate evidence.

The corrected driver uses the actual original checker pattern:
`inputs = [value.to(device) for value in reference.get_inputs()]`, with reference input
generation explicitly in the default CPU context, followed by transfer to the masked CUDA
ordinal 0. Its initial real packed weights, full dimensions, source/SO identity and the
planned eight T values are unchanged. The v1 result JSON was never written and is not cast
as a partial pass. A fresh v2 result and raw log are required; T=1 in v2 is part of the full
corrected fixture, not a repetition of a failed candidate for a favorable timing window.

No numerical reference change, tolerance change, evaluator change, score/timing execution,
N192 work or use of another model's optimization trace. This host correction does not admit
N64 production use or an official candidate.

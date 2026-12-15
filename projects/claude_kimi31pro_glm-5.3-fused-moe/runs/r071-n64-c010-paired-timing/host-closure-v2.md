# Metadata-only closure correction

`close-r071-v1.py` reached line 103 and raised `KeyError: 'T'` while constructing the
`nominal_max_abs_by_shape` dictionary. Raw `paired-result-v1.json` uses the key `shape`, while
the separately generated analysis uses `T`. The CPU check confirmed the raw shape order is
exactly 4096, 4127, 1, 8192, 512, 1000.

This happened after the raw-sample, admission, original object/SO/source and official
trajectory assertions, but before `paired-completion-v2.json` or `evidence-manifest-v1.json`
was written. The only generated file before the exception was the explicitly versioned
`driver-v1-v2.diff`. The failed closure script, raw traceback and launcher exit 1 are preserved.

`close-r071-v2.py` uses `shape` for this raw-result mapping and leaves all measured data,
clock-admission decisions and candidate decisions unchanged. It also excludes both generations of
closure log/launcher from the first manifest; those finished files are bound in the subsequent
registration-finalization record. This is a CPU-only evidence-format repair, not a model,
numerical test, warm-up, timing or kernel retry. The local 900 CUDA-event samples remain exactly
the one completed comparison's samples.

# C40 formal status

The original problem `check.py` was run byte-for-byte unchanged under the included progress_gate.py outer `runpy`/`sys.settrace` observational wrapper in the original problem cwd. It prints the original `PASS` and exit code 0. This covers all 6 shapes, all 3 seeds (42,123,456), and nominal/small_hidden/large_hidden, including actual C40 decode at shape 2.

The initial plain `python check.py` invocations were stopped before successful initialization and are recorded as incomplete, not numerical failures. A progress-only stack (`SIGUSR2` after faulthandler registration) showed initial loading in `reference.Model.__init__` CPU `normal_` at checker line 72, before ever calling C40. A separate large CPU `.normal_` test likewise saw long initialization, whereas a separate tensor RNG test on GPU was normal. Trace progress then reached every shape. The pre-existing progress-trace method is from C06; no reference/evaluator/check.score is monkey-patched.

Original `benchmark.py` is next, with exactly the same GPU5 UUID and launch env. Score is null until the raw six-shape median events and geometric mean have actually printed. Strict target remains >0.1440; C18 official best remains score baseline 0.0837 until C40 has full score.

Small/N C39 WMMA is rejected on raw matrix performance, despite correct math after fixes. It is not part of C40's path, so its prototype's extra matrix testing does not imply C40 didn't execute routed experts.

## Runtime mislaunch note

The first attempted benchmark command accidentally used a copied trace script whose `CHECK` constant still pointed to check.py because the source-string replacement used `/check.py` rather than `'check.py'`. Its stack confirmed it was a duplicate reference.Model CPU initialization and no benchmark event was produced. It was terminated and retained in `accidental-recheck.incomplete.log`. The score launch below directly runs `python3 -u benchmark.py` in the original problem directory with no outer tracer and no replacements. It must not be described as a second failed candidate, numerical failure, or benchmark result.

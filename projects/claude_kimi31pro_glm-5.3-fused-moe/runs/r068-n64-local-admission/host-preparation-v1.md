# R068 preparation ledger

- `build-n64-v1.log` is the retained pre-source preparer failure: its brittle assertion
  expected a particular C010 module-description ending. It ran before creating the new problem
  directory or compiling. `prepare_n64_v1.py` was corrected before any forward to locate and
  replace the unique `m.def("forward", ...)` line. This is a host preparation error, not a CUDA
  failure or a timing result.
- `build-n64-v2.log` and launcher record the one successful SM120 build. The exact CUDA source
  differs from SHA-pinned C010 in two `GemmShape<128,128,32>` declarations, both changed to
  `<128,64,32>`, and the module-description string. Nothing in reference, checker, stress,
  timing protocol or shape order was rewritten.
- `unit_n64_v1.py` was generated and reviewed but never run: the materializer moved a reference
  to `build_result` before its assignment. `prepare_unit_gate_v1.py` was corrected and generated
  `unit_n64_v2.py`, with build identity loaded before use. The v1 script remains as evidence of
  made-and-corrected preparation, not an actual failed test or forward.
- The corrected v2 numerical/cache gate was launched only once via
  `unit-n64-v2.log.launcher.json`; results are to be read from that raw log/result, not inferred
  from process activity. Its case timer is host wall bookkeeping inherited from the reviewed
  gate, not a CUDA-event timing sample and not accepted for performance comparisons.
- No old N192 object/source was edited. No candidate timing or official evaluation was invoked.
- The first two `close-r068-v1.py` invocations stopped at host-only bookkeeping assertions
  before writing the source diff, manifest or Dashboard record. They guessed 117, then 120
  distinct (T, seed, stress) keys. CPU inspection of the saved JSON actually proved 121 unique
  keys: 117 ordinary entries and four seed-987 nominal special-route entries at T=1,127,193,4127;
  thus stress totals are nominal=43, small_hidden=39 and large_hidden=39. No output changed.
  The saved CUDA gate and raw results are unchanged. The closure validator now reflects these
  counted records; both failed close logs are retained. These are not GPU repetitions.
- `close-r068-v3.log` retained a subsequent host assertion error: the reconstruction used
  template spellings without spaces, whereas the exact source uses `GemmShape<128, 128, 32>`.
  Direct source diff confirmed only the two spaced TB_N declarations and the module-description
  line changed. The reconstruction was corrected to spell the actual text, and the parent hash
  is now asserted too. This also happened before writing any manifest or Dashboard record.

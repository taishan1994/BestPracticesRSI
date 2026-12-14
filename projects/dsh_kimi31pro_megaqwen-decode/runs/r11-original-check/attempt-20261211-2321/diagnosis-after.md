# R11 original full gate — result

## Decision

PASS, as directly executed from the supplied local R11 source. No candidate source, weights, math, cache or partition changes were made in this verification round.

- Original `check.py`: actual process return `0`, CUDA language `cuda_raw`, numerical output `PASS`, including its original 8192/16 long-context spot check.
- Original `benchmark.py`: actual process return `0`, four `variant=solution` shapes printed, `RESULT: OK` and original `peak_fraction: 0.0344`.
- Check CID: `359379b7b0931e1fea7a7eddcc6cd7a0bd6c2b1101434bf1ac64106cec0537c0`.
- Benchmark CID: `45cae6d2b98479a6c4d21ede8001d6b9984b22557b73c2248ab2789ec2ce55f0`.

| Original ctx / decode | tok/s | decode wall (s) | initial prefill wall (s, not scored) |
| --- | ---: | ---: | ---: |
| 2048 / 64 | 4265.222 | 0.0150 | 0.7663 |
| 8192 / 64 | 2254.135 | 0.0284 | 2.7185 |
| 32768 / 32 | 1669.141 | 0.0192 | 15.0219 |
| 131072 / 16 | 544.765 | 0.0294 | 125.9566 |

The geometric mean of the printed four tok/s values is 1719.5149114933224. This is an **in-run original measurement, not a ranking or a confirmed optimization improvement**. The full geomean does not establish >4000.

## Executed mapping and five-direction closure

- Scheduling: R9 split branches (`32`, `(ctx+127)/128`, `(ctx+1023)/1024`, bounded by `128`/`ctx`) remain in `naive_kernels.cu:521-529`; no schedule source change occurred.
- Compute: both active dependency-free dual-Q kernels use 16-lane xor reductions and xor16 peer-score exchange. All three seeds / short cases and the original long-context numeric gate passed unchanged.
- Memory: independent K `uint4` at `p*128+(lane&15)*8` and V `uint2` at `p*128+lane*4` were the exact compiled mappings (`:231-234`, `:399-402`). The suspected re-use-of-K-offset error is not in this local source and was not re-introduced.
- Communication: no change was made to the intra-warp score exchange or eight-warp online-softmax state merging.
- Overlap: not profiled or changed; no MFU/MBU or overlap claim is made.

The empty legacy attention kernel and unused `warp_sum` produced only compiler warnings. `#pragma once in main file` also remained an existing nonfatal warning. No approximation, averaging mask, tolerance change or fallback was added.

## Identity and isolation

Executed local/remote SHA256:
- `solution.py`: `30e9826cd2a2f1d822ddbc2e29a67be76a552fb1adc8b3bcefe4a69fe44fd865`
- `naive_kernels.cu`: `fd799950d2664abdee824af6724b56132c4a5443180304e032352c59be5943c5`
- compiled `cuda.cuda.o`: `1e3e30bb6a4195ac6f11d2f231b8adf33176a775db6c372228fb5c7228285586`
- linked `rsi_mqa_r15_dualq_halfwarp_attention_v1.so`: `13db349eb84eef8fdac63be01c82eb15e42eef0f439d8bccc155e2d07c12f8d0`

Both actual Python commands ran with physical GPU5 (`GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`) under the same standard host lock path, sequentially and with the same isolated source/build snapshot. Each launch was gated on zero GPU5 compute owners. The official files' hashes stayed unchanged. Final observation was 0 MiB/0%, no compute owners and a free shared lock. Each `--rm` container was gone after its successful return; CID alone was not used as a correctness result.

The requested literal `problem.yaml_original` is absent from the remote original fixture directory. The active original `problem.yaml` used by `check.py`/`benchmark.py` has the pristine matching hash `bcc469e661dff9d16d85a4470a86b431f9cbdedc9eab281530bdfa497d64692e`; it was copied without editing to the owned evidence directory.

## Limitations

Check and benchmark used a fresh sequential lock hold each, rather than a single uninterrupted shell hold. Neither interrupt between them performed any candidate mutation. No matched-clock parent comparison or publication audit was performed. No external model's results or traces were used; only the user-nominated self-owned R9 locking method was inspected. Any later optimization must be evaluated separately, not inferred from this verification.

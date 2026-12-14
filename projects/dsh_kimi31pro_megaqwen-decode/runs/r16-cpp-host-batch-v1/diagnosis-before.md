# R16 host batch: scheduling hypothesis and evidence

## Scope and bottleneck
R14 had already passed the original seeds 42/123/456 and C8192 gate. Its Python public `decode_steps` crosses the extension boundary once per token. This leaves asynchronous CUDA launches while Python/Torch validates vectors each step. Host dispatch overhead is the candidate bottleneck; the four-layer dense math and full attention KV reads remain the dominant GPU work at longer sequences.

## Five views
- Schedule: benchmark with a single C++ entry per noise batch; each token calls *the same original step*; no graph, execution reuse, mask, or value copy.
- Compute: not changed. Forty-four weight tensors and thirteen scratch descriptors represent the same four layers. No kernels omitted.
- Memory: caller's hidden, four K, four V and contiguous per-token noise are retained. New allocations and same-address overwritten values are exercised against R14.
- Communication: no inter-GPU access; noise H2D remains in the official decode region.
- Overlap: no new stream, GIL release, or synchronization is introduced. Original torch benchmark synchronization stands.
- Efficiency: no MFU/MBU claim is inferred. Long shapes are memory/GPU dominated; eliminating a small host cost cannot by itself approach the 4000 tok/s geomean target.

## Expected and contrary signals
A host-only improvement is most plausible for short context, but the fixed GPU work may erase it. Repeat runs ~0.2–0.6% round either way mean no meaningful gain is established. R14 references are fixed by exact hashes and independently fetched original evidences; no other model's optimization traces are used.

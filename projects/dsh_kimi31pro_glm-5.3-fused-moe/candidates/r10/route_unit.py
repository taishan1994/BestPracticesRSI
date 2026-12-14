"""CPU compact-order metadata-only unit test; no GPU or grader required."""
import torch

E, T, K = 256, 129, 8
torch.manual_seed(20261211)
ids = torch.randint(E, (T, K), dtype=torch.int64)
counts = torch.bincount(ids.reshape(-1), minlength=E).to(torch.int32)
active = torch.nonzero(counts, as_tuple=True)[0]
counts = counts[active]
source_flat = torch.argsort(ids.reshape(-1), stable=True).contiguous()
expected = []
for e in active:
    expected.extend((ids.reshape(-1) == e).nonzero().reshape(-1).tolist())
assert source_flat.tolist() == expected
assert source_flat.numel() == T*K
assert torch.equal(ids.reshape(-1)[source_flat], torch.repeat_interleave(active, counts))
assert int(counts.sum()) == source_flat.numel()
print('CPU_COMPACT_ROUTING_PASS', source_flat.numel(), 'groups', active.numel())

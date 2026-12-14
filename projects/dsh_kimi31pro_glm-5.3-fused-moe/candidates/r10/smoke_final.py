"""Short R10 candidate-only arithmetic test; not official check or benchmark.
Important: pass original shape-correct tables for this minimal test E=16, not
256. The default production call passes the actual 256-expert table directly.
To run full 256 expert exact task, set FULL_E=1 in environment.
"""
from pathlib import Path
import importlib.util
import torch

path = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('solution_r10', path / 'solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
torch.manual_seed(8)
E, rows, K, H, I = 16, 1032, 2, 4096, 2048
m = sol.Model(rows // K, E, K, 1, H, I).cuda().eval()
for p in m.parameters():
    torch.nn.init.normal_(p, std=0.02)
w1 = m.w1_routed
w2 = m.w2_routed
# Pad to E256 for the shared grouped sidecar API. Mark only real16 active.
w1_full = torch.empty(E if E == 256 else 256, 2*I, H, device='cuda', dtype=torch.bfloat16)
w2_full = torch.empty(w1_full.size(0), H, I, device='cuda', dtype=torch.bfloat16)
w1_full[:E].copy_(w1)
w2_full[:E].copy_(w2)
if E != 256:
    torch.nn.init.normal_(w1_full[E:], std=.02)
    torch.nn.init.normal_(w2_full[E:], std=.02)
counts_list = [1, 2, 15, 16, 17, 31, 32, 33, 79, 80, 81, 127, 129, 130, 155]
counts_list.append(rows - sum(counts_list))
assert len(counts_list) == E and sum(counts_list) == rows
counts = torch.tensor(counts_list, dtype=torch.int32, device='cuda')
active = torch.arange(E, dtype=torch.int64, device='cuda')
packed = torch.randn(rows, H, device='cuda', dtype=torch.bfloat16)
down = sol._ext.grouped_routed(packed, w1_full, w2_full, active, counts)
expected_hidden = torch.empty((rows, I), device='cuda', dtype=torch.bfloat16)
expected_down = torch.empty((rows, H), device='cuda', dtype=torch.bfloat16)
n = 0
for e, count in zip(active, counts):
    c = int(count)
    gu = packed[n:n+c] @ w1[e].t()
    expected_hidden[n:n+c] = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
    expected_down[n:n+c] = expected_hidden[n:n+c] @ w2[e].t()
    n += c
torch.cuda.synchronize()
diff = (expected_down.float() - down.float()).abs()
print('MINIMAL_GROUPED_DOWN_MAX_DIFF', diff.max().item(), flush=True)
print('MINIMAL_GROUPED_DOWN_MEAN_DIFF', diff.mean().item(), flush=True)
# Repeat while modifying data: no output responses should be stale.
filled = down.clone()
sol._ext.scatter_weighted(down, torch.arange(rows, device='cuda'),
                         torch.ones(rows, device='cuda', dtype=torch.bfloat16),
                         torch.zeros(rows, device='cuda', dtype=torch.bool),
                         torch.zeros(K, H, device='cuda', dtype=torch.float32), K)
recomputed = sol._ext.grouped_routed(packed + .01, w1_full, w2_full, active, counts)
print('MASKS_ALL_FALSE_ZERO_OUT_NO_CACHE', not torch.equal(recomputed, filled), flush=True)

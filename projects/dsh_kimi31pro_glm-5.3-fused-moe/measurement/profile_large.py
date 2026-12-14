"""Profile the exact R7 large-shape compute stages, not a hypothetical model.

The math is the already validated forward. `record_function` only adds labels.
It is a diagnostic, not a timing candidate or grader modification.
"""
import importlib.util
import json
import sys
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference

spec = importlib.util.spec_from_file_location('candidate', '/kb/work/r7/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)


def traced_forward(self, x, expert_ids, expert_weights):
    if not self._ready:
        self._prepare()
    T, H = x.shape
    K, E, I = self.top_k, self.E, self.I
    with torch.profiler.record_function('01_route_metadata'):
        flat = expert_ids.reshape(-1)
        counts = torch.bincount(flat, minlength=256).to(torch.int32)
        active = torch.nonzero(counts, as_tuple=True)[0]
        counts = counts[active]
        order = torch.argsort(flat)
        M = int((((counts.max() + 15) // 16) * 16).item())
        within = torch.arange(M, device=x.device, dtype=torch.int32).unsqueeze(0)
        valid = within < counts[:, None]
        safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
    with torch.profiler.record_function('02_source_and_pack'):
        source_flat = order[offsets[:, None] + safe]
        packed = x.index_select(0, source_flat.reshape(-1) // K)
        packed = packed.reshape(active.numel(), M, H)
    with torch.profiler.record_function('03_grouped_gate_up_BMM'):
        gu = torch.bmm(packed, self._w1 if active.numel() == E else self._w1[active])
    with torch.profiler.record_function('04_cuda_swiglu'):
        hidden = torch.empty_like(gu[..., :I])
        sol._ext.swiglu(gu, hidden)
    with torch.profiler.record_function('05_grouped_down_BMM'):
        down = torch.bmm(hidden, self._w2 if active.numel() == E else self._w2[active])
    with torch.profiler.record_function('06_cuda_weighted_scatter'):
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        sol._ext.scatter_weighted(down, source_flat.reshape(-1),
                                  expert_weights.reshape(-1), valid.reshape(-1), accum, K)
    with torch.profiler.record_function('07_shared_and_merge'):
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :I]) * gs[:, I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)

sol.Model.forward = traced_forward
reference.T = 512
torch.manual_seed(2026)
inputs = [v.cuda() for v in reference.get_inputs()]
with torch.no_grad():
    for _ in range(3):
        model(*inputs)
    torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                       torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=True) as profile:
    with torch.no_grad():
        for _ in range(5):
            model(*inputs)
        torch.cuda.synchronize()
rows = []
for item in profile.key_averages():
    cuda_us = getattr(item, 'cuda_time', 0.0) or 0.0
    if item.count:
        rows.append({'name': item.key, 'count': int(item.count),
                     'cpu_us': float(item.cpu_time),
                     'cuda_us': float(cuda_us)})
path = '/kb/work/r7/profile-large.json'
Path(path).write_text(json.dumps(rows, indent=2))
filtered = [r for r in rows if r['cuda_us'] > 0 or r['name'].startswith(('01_', '02_', '03_', '04_', '05_', '06_', '07_'))]
print(json.dumps(filtered, indent=2), flush=True)
print('WROTE', path, flush=True)


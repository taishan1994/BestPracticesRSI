"""Add a profiler label around the actual CUTLASS PyBind call.

Preserves the candidate's full forward math and input data. Only diagnostic
instrumentation; never replaces benchmark.py or check.py.
"""
import importlib.util
import json
from pathlib import Path
import sys
import torch
import torch.nn as nn

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference
spec = importlib.util.spec_from_file_location('r11_profile', '/kb/work/r11/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)


def labelled_low_token(self, x, expert_ids, expert_weights, flat, K, E, H):
    counts = torch.bincount(flat, minlength=E).to(torch.int32)
    active = torch.nonzero(counts, as_tuple=True)[0]
    counts = counts[active]
    source_flat = torch.argsort(flat, stable=True).contiguous()
    packed = x.index_select(0, source_flat // K)
    with torch.profiler.record_function('CPP_FULL_GROUPED_ROUTING'):
        down = sol._ext.grouped_routed(packed, self.w1_routed, self.w2_routed, active, counts)
    accum = torch.zeros(x.shape[0], H, device=x.device, dtype=torch.float32)
    valid = torch.ones(flat.numel(), device=x.device, dtype=torch.bool)
    sol._ext.scatter_weighted(down, source_flat, expert_weights.reshape(-1), valid, accum, K)
    sx = x if x.shape[0] % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -x.shape[0] % 16))
    gs = torch.matmul(sx, self.w1_shared[0].T)
    hs = nn.functional.silu(gs[..., :self.I]) * gs[..., self.I:]
    shared = torch.matmul(hs, self.w2_shared[0].T)
    return (accum + shared[:x.shape[0]]).to(torch.bfloat16)


sol.Model._low_token = labelled_low_token
reference.T = 512
torch.manual_seed(1)
inputs = [t.cuda() for t in reference.get_inputs()]
with torch.no_grad():
    for _ in range(3):
        model(*inputs)
    torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                   torch.profiler.ProfilerActivity.CUDA]) as profile:
    with torch.no_grad():
        for _ in range(3):
            model(*inputs)
        torch.cuda.synchronize()
rows = [{'name': e.key, 'cpu_us': e.cpu_time, 'cuda_us': e.cuda_time}
        for e in profile.key_averages() if e.cpu_time > 50 or e.cuda_time > 50]
p = Path('/kb/work/r11/profile-inner-call.json')
p.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2), flush=True)
print('WROTE', p, flush=True)

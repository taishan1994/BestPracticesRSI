"""Measure small GEMVs under the benchmark's actual cold-L2 boundary.

A diagnostic, using the frozen timing module's exact warmup and L2 flush.
Neither bypasses the official result nor changes the candidate math.
"""
import importlib.util
import json
from pathlib import Path
import sys
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
sys.path.insert(0, str(ROOT))
from src.eval.timing import time_variant, _l2_flush
import reference

use_profile = data_scope = False
spec = importlib.util.spec_from_file_location('candidate_l2', '/kb/work/r7/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = 1
torch.manual_seed(2026)
inputs = [v.cuda() for v in reference.get_inputs()]
with torch.no_grad():
    for _ in range(10):
        model(*inputs)
    torch.cuda.synchronize()
result = time_variant(model, inputs, shape_idx=2, variant='cold_l2_profile', iters=15, warmup=10)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                       torch.profiler.ProfilerActivity.CUDA]) as profile:
    with torch.no_grad():
        for _ in range(10):
            _l2_flush()
            torch.cuda.synchronize()
            model(*inputs)
            torch.cuda.synchronize()
rows = []
for item in profile.key_averages():
    if item.cpu_time < 10 and item.cuda_time < 10:
        continue
    rows.append({'name': item.key, 'calls': int(item.count), 'cpu_us': float(item.cpu_time),
                 'cuda_us': float(item.cuda_time)})
payload = {'median_ms_through_original_time_variant': result, 'profile': rows}
path = Path('/kb/work/r7/profile-l2-small.json')
path.write_text(json.dumps(payload, indent=2))
print(json.dumps(payload, indent=2), flush=True)
print('WROTE', path, flush=True)

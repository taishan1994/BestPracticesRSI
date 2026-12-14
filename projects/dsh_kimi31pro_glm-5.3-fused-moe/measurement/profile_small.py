"""Diagnostic-only profile of the actual small-GEMV kernels on a real input.

Never reads how the caller invokes a grader; all outputs/times are raw torch
profiler observations. This is not a scoring replacement.
"""
import importlib.util
import sys
from pathlib import Path
import json
import time
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference

spec = importlib.util.spec_from_file_location('candidate', sys.argv[1])
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load(sys.argv[2], map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = 1
torch.manual_seed(2026)
inputs = [t.cuda() for t in reference.get_inputs()]
with torch.no_grad():
    for _ in range(10):
        model(*inputs)
    torch.cuda.synchronize()
label = Path(sys.argv[1]).parent.name
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                      torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.no_grad():
        for _ in range(10):
            model(*inputs)
        torch.cuda.synchronize()
rows = []
for item in prof.key_averages():
    if int(item.count) == 0: continue
    row = {'name': item.key, 'calls': int(item.count),
           'cpu_time_us': float(item.cpu_time),
           'cuda_time_us': float(item.cuda_time)}
    if 'small_' in item.key or row['cuda_time_us'] > 0:
        rows.append(row)
print(json.dumps(rows, indent=2), flush=True)
profile_json = Path('/kb/work') / label / 'small-profiler.json'
profile_json.write_text(json.dumps(rows, indent=2))
print('WROTE', profile_json, flush=True)

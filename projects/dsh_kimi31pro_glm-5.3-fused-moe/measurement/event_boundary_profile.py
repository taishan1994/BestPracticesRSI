"""Measure small-GEMV wrapper host and event boundary costs on the real path.

Same state, weights, and model as the original benchmark, with only profiler
instrumentation. Diagnostic only, not a replacement for original score.
"""
import importlib.util
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
sys.path.insert(0, str(ROOT))
from src.eval.timing import _l2_flush, time_variant
import reference
spec = importlib.util.spec_from_file_location('small_l2_detail', '/kb/work/r7/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = 1
torch.manual_seed(2026)
input_values = [v.cuda() for v in reference.get_inputs()]
for _ in range(10):
    with torch.no_grad():
        model(*input_values)
torch.cuda.synchronize()

results = time_variant(model, input_values, shape_idx=2, variant='frozen_host', iters=15, warmup=10)
profile_data=[]
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.no_grad():
        for _ in range(15):
            _l2_flush()
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.profiler.record_function('HOST_FULL_MODEL'):
                ans = model(*input_values)
            end_event.record()
            torch.cuda.synchronize()
rows=[]
for e in prof.key_averages():
    if e.cpu_time < 1 and e.cuda_time < 1:
        continue
    rows.append({'name':e.key, 'calls':e.count, 'cpu_us':e.cpu_time, 'cuda_us':e.cuda_time})
p=Path('/kb/work/r7/host-profile-small.json')
p.write_text(json.dumps({'original_time_variant_ms': results, 'profile':rows}, indent=2))
print(json.dumps({'original_time_variant_ms': results, 'profile':rows}, indent=2), flush=True)
print('WROTE', p, flush=True)

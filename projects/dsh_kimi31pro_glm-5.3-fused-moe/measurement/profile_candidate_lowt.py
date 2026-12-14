"""Profile an existing researched R11/R12 candidate at one real mid-T shape.

Only observation. The heavyweight reference parameter initialization is not
included in the timings; actual inputs and weights remain the task tensors.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
import pynvml

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
sys.path.insert(0, str(ROOT))
import reference
from src.eval.timing import time_variant

source = Path(sys.argv[1])
tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 512
out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else source.parent / 'profile-t512.json'
assert source.is_file(), source
assert source.parent.name in {'r11', 'r12'}, 'only project candidates'
assert tokens in {512, 1000}
spec = importlib.util.spec_from_file_location('prof_' + source.parent.name, source)
sol = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = tokens
torch.manual_seed(2026)
inputs = [v.cuda() for v in reference.get_inputs()]

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByUUID(b'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36')

def clocks():
    return [pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
            pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)]

with torch.no_grad():
    before = clocks()
    clean_ms = float(time_variant(model, inputs, shape_idx=4,
                                 variant='profile_candidate_' + source.parent.name,
                                 iters=15, warmup=10))
    after = clocks()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, with_stack=False, profile_memory=False) as prof:
        model(*inputs)
torch.cuda.synchronize()

def row(event):
    return {
        'name': event.key,
        'count': event.count,
        'cpu_ms_total': event.self_cpu_time_total / 1000.0,
            'cuda_ms_total': getattr(event, 'self_device_time_total', getattr(event, 'self_cuda_time_total', 0.0)) / 1000.0,
    }

Events = list(prof.key_averages())
Events.sort(key=lambda e: getattr(e, 'self_cuda_time_total', 0), reverse=True)
args = prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=50)
print(args, flush=True)
print('\n\nCPU attribution', flush=True)
print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=35), flush=True)
sidecars = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.parent.iterdir() if p.suffix in {'.cu', '.cuh'} and p.is_file()}
report = {
    'source': str(source),
    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'sidecars_sha256': sidecars,
    'T': tokens,
    'clean_median_ms': clean_ms,
    'clean_clocks_before': before,
    'clean_clocks_after': after,
    'clean_same_clock': before == after,
    'gpu_events': Events[:50],
    'cpu_events': sorted([{**row(e), 'cpu_ms_total': e.self_cpu_time_total / 1000.0}
                          for e in Events],
                         key=lambda x: x['cpu_ms_total'], reverse=True)[:35],
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(report, indent=2) + '\n')
print(f'WROTE {out_path}', flush=True)

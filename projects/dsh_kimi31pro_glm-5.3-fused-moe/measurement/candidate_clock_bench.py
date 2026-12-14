"""Fast development timing, reusing an existing state and standard time_fn."""
import importlib.util
import sys
from pathlib import Path
import json
import statistics
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent.parent))
import reference
from src.eval.timing import time_fn
import shapes

spec = importlib.util.spec_from_file_location('candidate', sys.argv[1])
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state_path = sys.argv[2]
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(torch.load(state_path, map_location='cuda', weights_only=True))
selected = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 7, 129, 512, 1000, 4096]
repeat = int(sys.argv[4]) if len(sys.argv) > 4 else 1
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByUUID('GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36')
results = []
for tokens in selected:
    reference.T = tokens
    torch.manual_seed(2026)
    inputs = [t.cuda() for t in reference.get_inputs()]
    trials = []
    for _ in range(repeat):
        before = [pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM), pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)]
        ms = time_fn(model, inputs, iters=15, warmup=10)
        after = [pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM), pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)]
        if after != before or before != [2422, 12481]:
            print(f'T={tokens} REJECTED_CLOCK before={before} after={after}', flush=True)
            continue
        flops = tokens * 9 * 50331648
        tflops = flops / ms / 1e9
        trials.append({'ms': ms, 'tflops': tflops, 'fraction': tflops / 500, 'clock_before': before, 'clock_after': after})
    if len(trials) < repeat:
        print(f'T={tokens} CLOCK_GATE_FAILED', flush=True)
        raise RuntimeError('Clock-consistency gate failed')
    record = {'T': tokens, 'trials': trials}
    print(json.dumps(record), flush=True)
    results.append(record)
print(json.dumps({'measurements': results}, indent=2), flush=True)

"""Candidate R3 quick comma-separated single-shape timing with saved state.
Used only for developer screening. Never claims the frozen leaderboard score.
"""
from pathlib import Path
import importlib.util, sys, time, statistics
import torch
sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
import reference
from src.eval.timing import time_fn

spec = importlib.util.spec_from_file_location('candidate', sys.argv[1])
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load(sys.argv[2], map_location='cuda', weights_only=True)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
for token in [int(v) for v in sys.argv[3].split(',')]:
    reference.T = token
    torch.manual_seed(2026)
    values = [v.cuda() for v in reference.get_inputs()]
    ms = time_fn(model, values, iters=15, warmup=10)
    flops = token * 9 * 50331648
    print(f'T={token} ms={ms} tflops={flops / ms / 1e9} fraction={flops / ms / 1e9 / 500}', flush=True)

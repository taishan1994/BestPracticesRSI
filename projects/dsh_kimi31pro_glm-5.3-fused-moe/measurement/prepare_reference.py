"""Prepare one reusable reference state for development candidates.

This is explicitly NOT the official benchmark. It avoids repeated ~180s CPU
initialization during programmer diagnostics. Official check.py and benchmark.py
are unchanged and still control correctness and final measurements.
"""
import sys
import time
import torch
from pathlib import Path

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference
reference.T = 1
torch.manual_seed(9981)
start = time.time()
model = reference.Model(*reference.get_init_inputs())
tensors = {key: value.detach().contiguous() for key, value in model.state_dict().items()}
path = Path(sys.argv[1])
torch.save(tensors, path)
print(f'saved {path} elapsed={time.time() - start}', flush=True)

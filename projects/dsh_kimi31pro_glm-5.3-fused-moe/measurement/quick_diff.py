"""Fast development differential test using one reference model and inputs.

The frozen `check.py` is still required for promotion. This tool exists so
routing/layout bugs are found without six consecutive CPU weight initializations.
"""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys
import time
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference

ap = argparse.ArgumentParser()
ap.add_argument('candidate', type=Path)
ap.add_argument('--token-counts', type=int, nargs='+', default=[1, 7, 129])
args = ap.parse_args()
spec = importlib.util.spec_from_file_location('candidate', args.candidate)
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
reference.T = 1
torch.manual_seed(9981)
t0 = time.time()
ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
print('reference_initialized', time.time() - t0, flush=True)
cand = sol.Model(*reference.get_init_inputs()).cuda().eval()
cand.load_state_dict(ref.state_dict())
with torch.no_grad():
    for t in args.token_counts:
        reference.T = t
        torch.manual_seed(42)
        source = [v.cuda() for v in reference.get_inputs()]
        torch.manual_seed(7)
        a = ref(*source)
        b = cand(*source)
        diff = (a.float() - b.float()).abs()
        allowed = 0.08 + 0.08 * a.float().abs()
        bad = int((diff > allowed).sum())
        print(f'T={t} bad={bad} max={diff.max().item():.6g} refmax={a.abs().max().item():.6g}', flush=True)
        assert bad == 0
print('DEVELOPMENT DIFFERENTIAL PASS', flush=True)

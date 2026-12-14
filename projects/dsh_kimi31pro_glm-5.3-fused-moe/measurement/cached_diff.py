"""Cached-state development differential; never a solver nor official grader."""
import importlib.util
from pathlib import Path
import sys
import torch

PROBLEM = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(PROBLEM))
import reference

state_path, candidate_path = map(Path, sys.argv[1:3])
T = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 7, 129]
spec = importlib.util.spec_from_file_location('candidate', candidate_path)
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load(state_path, map_location='cuda', weights_only=True)
reference.T = 1
with torch.device('meta'):
    ref = reference.Model(*reference.get_init_inputs()).eval()
# Materialize storage without CPU initialization; all values come from the
# development-only saved reference state.
ref = ref.to_empty(device='cuda')
ref.load_state_dict(state)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
for tokens in T:
    reference.T = tokens
    torch.manual_seed(42)
    inputs = [t.cuda() for t in reference.get_inputs()]
    with torch.no_grad():
        a = ref(*inputs)
        b = model(*inputs)
    diff = (a.float() - b.float()).abs()
    allowed = .08 + .08 * a.float().abs()
    failed = int((diff > allowed).sum())
    print(f'T={tokens} bad={failed} max={diff.max().item():.8g}', flush=True)
    if failed:
        raise AssertionError(f'Tolerance failure at T={tokens}')
print('DEVELOPMENT DIFFERENTIAL PASS', flush=True)

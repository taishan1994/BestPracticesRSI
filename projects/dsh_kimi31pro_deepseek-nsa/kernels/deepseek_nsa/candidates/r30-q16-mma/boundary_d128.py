"""Additional original-tolerance reference checks; no scoring or oracle edits."""
import importlib.util
import sys
from pathlib import Path
import torch

source = Path('/workspace/kernels/deepseek_nsa/candidates/r30-q16-mma/solution.py')
sys.path.insert(0, '/workspace/upstream/kernelbench/benchmarks/cuda/problems-rtxpro6000/02_deepseek_nsa')
import reference
spec = importlib.util.spec_from_file_location('r30_boundary', source)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for s in (1, 2, 3, 63, 64, 65):
    d = 128
    reference.B, reference.H, reference.S, reference.D = 1, 1, s, d
    init = reference.get_init_inputs()
    torch.manual_seed(42)
    q, k, v = [x.cuda() for x in reference.get_inputs()]
    target = reference.Model(*init).cuda().eval()(q, k, v)
    got = mod.Model(*init).cuda().eval()(q, k, v)
    delta = (got.float() - target.float()).abs()
    bad = (delta > .1 + .1 * target.float().abs()).sum().item()
    causal_error = (got[:, :, min(s - 1, 14)].float() - v[:, :, min(s - 1, 14)].float()).abs().max().item()
    print('BOUNDARY_D128', s, 'max_abs', delta.max().item(), 'bad', bad,
          'one_causal_key_max_abs', causal_error, flush=True)
    assert bad == 0, (s, d, delta.max().item(), bad)
    assert causal_error == 0, (s, causal_error)
print('R30_BOUNDARY_D128_PASS', flush=True)

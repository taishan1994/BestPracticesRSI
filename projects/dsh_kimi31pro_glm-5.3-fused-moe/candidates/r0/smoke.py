"""Model and input-free reference output check for small GLM-MoE cases."""
import importlib.util
import sys
from pathlib import Path
import torch

HERE = Path("/kb/bench/problems-rtxpro6000/01_glm52_fused_moe")
sys.path.insert(0, str(HERE))
import reference

spec = importlib.util.spec_from_file_location("candidate", "/kb/work/r0/solution.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)

for T in (1, 13, 32, 129):
    reference.T = T
    torch.manual_seed(42)
    ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
    cand = sol.Model(*reference.get_init_inputs()).cuda().eval()
    cand.load_state_dict(ref.state_dict())
    inputs = [x.cuda() for x in reference.get_inputs()]
    with torch.no_grad():
        a = ref(*inputs)
        b = cand(*inputs)
    diff = (a.float() - b.float()).abs()
    allowed = 0.08 + 0.08 * a.float().abs()
    print(f"T={T}: max={diff.max().item():.6g} bad={(diff > allowed).sum().item()}"
          f" ref_absmax={a.abs().max().item():.4g} sol_absmax={b.abs().max().item():.4g}", flush=True)
    assert torch.allclose(a.float(), b.float(), atol=0.08, rtol=0.08)
print("SMOKE PASS")

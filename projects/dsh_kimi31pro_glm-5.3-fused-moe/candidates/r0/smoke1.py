"""Minimal correctness test; exercises both routed and shared paths."""
import importlib.util
import sys
from pathlib import Path
import torch
sys.path.insert(0, "/kb/bench/problems-rtxpro6000/01_glm52_fused_moe")
import reference
spec = importlib.util.spec_from_file_location("candidate", "/kb/work/r0/solution.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
reference.T = 1
ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
cand = sol.Model(*reference.get_init_inputs()).cuda().eval()
cand.load_state_dict(ref.state_dict())
torch.manual_seed(42)
inputs = [x.cuda() for x in reference.get_inputs()]
with torch.no_grad():
    a = ref(*inputs)
    b = cand(*inputs)
diff = (a.float() - b.float()).abs()
print(f"max={diff.max().item():.6g}; ref_absmax={a.abs().max().item():.4g}; PASS={torch.allclose(a.float(), b.float(), atol=0.08, rtol=0.08)}", flush=True)

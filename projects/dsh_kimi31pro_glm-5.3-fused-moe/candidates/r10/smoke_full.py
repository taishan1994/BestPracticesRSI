"""Official reference short differential: one real T=129 full model, no benchmark."""
from pathlib import Path
import sys
import time
import torch
import solution

root = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(root))
import reference
reference.T = 129
torch.manual_seed(42)
start = time.time()
ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
print('reference_ready', time.time()-start, flush=True)
cand = solution.Model(*reference.get_init_inputs()).cuda().eval()
cand.load_state_dict(ref.state_dict())
src = [t.cuda() for t in reference.get_inputs()]
with torch.no_grad():
    expected = ref(*src)
    print('reference_output_ready', time.time()-start, flush=True)
    actual = cand(*src)
diff = (expected.float() - actual.float()).abs()
allowed = .08 + .08 * expected.float().abs()
print('R10_REAL_T129_REF_BAD', int((diff > allowed).sum()),
      'MAX_DIFF', diff.max().item(), 'MEAN_DIFF', diff.mean().item(),
      'REF_MAX', expected.abs().max().item(), flush=True)

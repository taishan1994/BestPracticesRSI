"""Validate replay correctness under changing values, addresses and weights.

This is non-timing verification, not official check.py. It proves the captured
kernel path cannot return stale output simply because test input IDs repeat.
"""
import importlib.util
import sys
from pathlib import Path
import torch

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference

spec = importlib.util.spec_from_file_location('candidate', sys.argv[2])
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load(sys.argv[1], map_location='cuda', weights_only=True)
reference.T = 1
with torch.device('meta'):
    ref = reference.Model(*reference.get_init_inputs()).eval()
ref = ref.to_empty(device='cuda')
ref.load_state_dict(state)
cand = sol.Model(*reference.get_init_inputs()).cuda().eval()
cand.load_state_dict(state)
with torch.no_grad():
    prior_outputs = []
    for seed in [42, 43, 456, 123, 42]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        fresh = [v.cuda() for v in reference.get_inputs()]
        # Independent storage, not reused output or the capture's input address.
        fixed = [v.clone() for v in fresh]
        ref_value = ref(*fresh)
        actual = cand(*fixed)
        delta = (ref_value.float() - actual.float()).abs()
        bad = int((delta > 0.08 + 0.08 * ref_value.abs()).sum())
        print('seed', seed, 'bad', bad, 'max', float(delta.max()), flush=True)
        assert bad == 0
        prior_outputs.append((fixed, ref_value, actual))
    # Replaying later inputs must not retroactively alter earlier returned tensors.
    for fixed, expected, actual in prior_outputs:
        assert torch.equal(actual.float(), expected.float()) or torch.allclose(actual.float(), expected.float(), atol=0.08, rtol=0.08)
    damaged = {}
    # Change every routed gate/up weight significantly and rebuild graph state.
    with torch.no_grad():
        cand.w1_routed.mul_(0.01)
    test_seed = 139
    torch.manual_seed(test_seed)
    inputs = [v.cuda() for v in reference.get_inputs()]
    ref.load_state_dict(cand.state_dict())
    expected = ref(*inputs)
    actual = cand(*inputs)
    diff = (expected.float() - actual.float()).abs()
    assert int((diff > 0.08 + 0.08 * expected.abs()).sum()) == 0
print('REPLAY STATE/INPUT MUTATION PASS', flush=True)

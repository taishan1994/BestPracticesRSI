"""Check exact-routed and big-T preparation transitions using the original reference."""
from pathlib import Path
import importlib.util
import hashlib
import sys
import torch

state_path = Path('/kb/work/reference_dev_9981.pt')
candidate_path = Path(sys.argv[1])
problem = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(problem))
import reference

spec = importlib.util.spec_from_file_location('sequence_candidate', candidate_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
state = torch.load(state_path, map_location='cuda', weights_only=True)
reference.T = 1
with torch.device('meta'):
    ref = reference.Model(*reference.get_init_inputs()).eval()
ref = ref.to_empty(device='cuda')
ref.load_state_dict(state)
model = module.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
print('WRAPPER_SHA256', hashlib.sha256(candidate_path.read_bytes()).hexdigest(), flush=True)


def check_one(tokens, seed, label):
    reference.T = tokens
    torch.manual_seed(seed)
    inputs = [t.cuda() for t in reference.get_inputs()]
    with torch.no_grad():
        expected = ref(*inputs)
        actual = model(*inputs)
    diff = (expected.float() - actual.float()).abs()
    allowed = .08 + .08 * expected.float().abs()
    bad = int((diff > allowed).sum().item())
    max_diff = float(diff.max().item())
    print({'step': label, 'tokens': tokens, 'bad': bad, 'max': max_diff,
           'prepare_ready': bool(model._ready)}, flush=True)
    if bad:
        raise AssertionError(label)
    del expected, actual, inputs, diff, allowed


# This deliberately crosses both paths and then reloads the actual current state.
for index, (tokens, seed, label) in enumerate([
        (1000, 42, 'first_exact_count_T1000_without_BMM_prepare'),
        (1024, 43, 'exact_count_T1024'),
        (4096, 42, 'big_T_does_prepare_real_weights'),
        (1000, 44, 'return_to_exact_count_after_big_T')]):
    check_one(tokens, seed, label)
model.load_state_dict(state)
check_one(1000, 45, 'after_load_state_dict_exact_count')
check_one(4096, 43, 'after_load_state_dict_big_T_prepare')
torch.cuda.synchronize()
print('SEQUENCE_DIFFERENTIAL_PASS', flush=True)

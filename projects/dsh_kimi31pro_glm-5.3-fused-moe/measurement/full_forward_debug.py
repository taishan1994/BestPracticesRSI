"""Same-process full-forward versus reference and explicit component math."""
import importlib.util, sys, torch, hashlib
import torch.nn.functional as F
sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
import reference
spec = importlib.util.spec_from_file_location('cand', '/kb/work/r3/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
with torch.device('meta'):
    ref = reference.Model(*reference.get_init_inputs()).eval()
ref = ref.to_empty(device='cuda')
ref.load_state_dict(state)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = 1
torch.manual_seed(42)
x, ids, weights = [a.cuda() for a in reference.get_inputs()]
print('xhash', hashlib.sha256(x.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest(), flush=True)
print('ids', ids.tolist(), flush=True)
print('weights', weights.tolist(), flush=True)
with torch.no_grad():
    expected = ref(x, ids, weights)
    actual = model(x, ids, weights)
    gs = x @ model._w1s
    shared_formula = (F.silu(gs[:, :2048]) * gs[:, 2048:]) @ model._w2s
    manual_routed = torch.zeros((1, 4096), device='cuda')
    for k, e in enumerate(ids.reshape(-1).tolist()):
        gu = x @ model._w1[e]
        h = F.silu(gu[:, :2048]) * gu[:, 2048:]
        manual_routed += h @ model._w2[e] * weights.reshape(-1)[k].float()
    manual = (shared_formula + manual_routed).bfloat16()
    print('manual vs ref max', (manual.float() - expected.float()).abs().max().item(), flush=True)
    print('manual vs actual max', (manual.float() - actual.float()).abs().max().item(), flush=True)
    print('expected_first16', expected[0, :16].tolist(), flush=True)
    print('actual_first16', actual[0, :16].tolist(), flush=True)
    print('shared_first4', shared_formula[0, :4].tolist(), 'manual_routed', manual_routed[0, :4].tolist(), flush=True)
    for label, output in [('ref', expected), ('cand', actual), ('manual', manual)]:
        print(label, 'mean', output.float().mean().item(), 'absmean', output.float().abs().mean().item(), 'maxabs', output.float().abs().max().item(), flush=True)

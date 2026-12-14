"""Per-component reference comparison using the cached reference state.

This explicitly evaluates one shared expert, one direct routed expert against
the actual R2/R3 packed block layout, plus the reference's exact reordered sum.
It detects whether differences are caused by the shared branch or by an expert
label mismatch; merely checking the final all-reduce output is inconclusive.
"""
from pathlib import Path
import importlib.util
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
import reference

state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
with torch.device('meta'):
    ref = reference.Model(*reference.get_init_inputs()).eval()
ref = ref.to_empty(device='cuda')
ref.load_state_dict(state)
candidate = importlib.util.spec_from_file_location('cand', '/kb/work/r3/solution.py')
cand = importlib.util.module_from_spec(candidate)
candidate.loader.exec_module(cand)
model = cand.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
reference.T = 1
torch.manual_seed(42)
x, ids, weights = [v.cuda() for v in reference.get_inputs()]
model._prepare()

# Compare experts and shared directly with the unpacked reference formula.
xf = x.float()
with torch.no_grad():
    sh_ref = reference._silu_mul_down(xf, ref.w1_shared[0].float(), ref.w2_shared[0].float())
    sh = torch.matmul(F.silu(x @ model._w1s[:, :2048]) * (x @ model._w1s[:, 2048:]), model._w2s)
    print('shared_diff', (sh - sh_ref).abs().max().item(), 'ref_abs', sh_ref.abs().max().item(), flush=True)
    print('ref_shared_first8', sh_ref[0, :8].tolist(), 'cand', sh[0, :8].tolist(), flush=True)
    # Same formula as the actual selected expert owner, not an assumed e=index.
    flat = ids.reshape(-1)
    order = torch.argsort(flat)
    active = torch.unique(flat)
    print('flat_ids', flat.tolist(), 'order', order.tolist(), 'active', active.tolist(), flush=True)
    print('expert_weights', [float(v) for v in weights.reshape(-1)], flush=True)
    for slot in range(8):
        e = int(active[slot])
        x_ref = reference._silu_mul_down(xf, ref.w1_routed[e].float(), ref.w2_routed[e].float())
        x_cand = torch.matmul(F.silu(x @ model._w1[e, :, :2048]) * (x @ model._w1[e, :, 2048:]), model._w2[e])
        delta = (x_cand - x_ref).abs().max().item()
        print(f'expert {e}: diff={delta:.7f} ref_abs={x_ref.abs().max().item():.5f}', flush=True)
    # Reference normal order contribution versus a source-packed per-lane gather.
    routed_ref = ref(x, ids, weights).float() - sh_ref
    print('routed reference sum mean', routed_ref[0].mean().item(), flush=True)
    routed_cand_loop = torch.zeros_like(routed_ref)
    for k, e_raw in enumerate(ids.reshape(-1).tolist()):
        y = reference._silu_mul_down(xf, ref.w1_routed[e_raw].float(), ref.w2_routed[e_raw].float())
        routed_cand_loop += y * weights.reshape(-1)[k].float()
    print('per-expert sum mismatch vs reference', (routed_cand_loop - routed_ref).abs().max().item(), flush=True)

    # Actual R3 pack route and scalar scatter with reference fp32 GEMM arithmetic.
    lanes = 16
    counts = torch.ones(len(active), dtype=torch.int32, device='cuda')
    offsets = torch.arange(len(active), dtype=torch.int64, device='cuda')
    owners = torch.arange(len(active), dtype=torch.int32, device='cuda')
    starts = torch.zeros(len(active), dtype=torch.int32, device='cuda')
    packed = torch.full((len(active), lanes, 4096), float('nan'), dtype=torch.bfloat16, device='cuda')
    cand._ext.pack(x, order, offsets, owners, starts, counts, packed, 8)
    gu = torch.bmm(packed.float(), model._w1[active].float())
    hidden = torch.empty_like(gu[:, :, :2048])
    cand._ext.swiglu(gu, hidden)
    down = torch.bmm(hidden, model._w2[active].float())
    scatter_accum = torch.zeros((1, 4096), device='cuda')
    cand._ext.scatter(down, order, offsets, owners, starts, counts, weights, scatter_accum, 8)
    out = torch.empty(1, 4096, dtype=torch.bfloat16, device='cuda')
    cand._ext.merge(out, scatter_accum, sh.float())
    d = (ref(x, ids, weights).float() - out.float()).abs()
    print('actual packed route diff', d.max().item(), 'bad', int((d > .08 + .08 * ref(x, ids, weights).float().abs()).sum()), flush=True)
    dsum = (routed_ref - scatter_accum).abs().max().item()
    print('packed routed vs reference', dsum, flush=True)
    print('shared_signal sign', routed_ref.dot(scatter_accum).item(), flush=True)
    print('weight_copies_exact', bool(torch.equal(model._w1, ref.w1_routed.transpose(1, 2))), flush=True)


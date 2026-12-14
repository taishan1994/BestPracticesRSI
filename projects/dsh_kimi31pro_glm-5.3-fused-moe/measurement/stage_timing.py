"""Independent phase timing of the exact R12 T=512 compute path.

Diagnostic only; the official full forward is measured separately here using
its frozen time_variant. The segmented helpers preserve the original math
and current input/weights; staging is explicit, not a score substitution.
"""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import sys
import torch
import torch.nn as nn

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
sys.path.insert(0, str(ROOT))
from src.eval.timing import time_variant
import reference


spec = importlib.util.spec_from_file_location('phase_r12', '/kb/work/r12/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)


def geometry(x, ids, model):
    T, H = x.shape
    K = ids.shape[1]
    flat = ids.reshape(-1)
    counts0 = torch.bincount(flat, minlength=model.E).to(torch.int32)
    active = torch.nonzero(counts0, as_tuple=True)[0]
    counts = counts0[active]
    order = torch.argsort(flat)
    m = int(((counts.max() + 15) // 16 * 16).item())
    within = torch.arange(m, device=x.device, dtype=torch.int32).unsqueeze(0)
    valid = within < counts[:, None]
    safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
    offsets = (counts.cumsum(0) - counts).to(torch.int64)
    source_flat = order[offsets[:, None] + safe]
    packed = x.index_select(0, source_flat.reshape(-1) // K).reshape(active.numel(), m, H)
    return SimpleNamespace(m=m, active=active, valid=valid, source=source_flat, packed=packed)


def main():
    model = sol.Model(*reference.get_init_inputs()).cuda().eval()
    model.load_state_dict(state)
    model._prepare()
    reference.T = 512
    torch.manual_seed(2026)
    x, ids, weights = [v.cuda() for v in reference.get_inputs()]
    geo = geometry(x, ids, model)
    k, e = ids.shape[1], model.E
    w1 = model._w1 if geo.active.numel() == e else model._w1[geo.active]
    w2 = model._w2 if geo.active.numel() == e else model._w2[geo.active]
    p, src, valid = geo.packed, geo.source.reshape(-1), geo.valid.reshape(-1)
    wts = weights.reshape(-1)
    T, H, I = x.shape[0], model.H, model.I

    def routed_math():
        gu = torch.bmm(p, w1)
        hidden = torch.empty_like(gu[..., :I])
        sol._ext.swiglu(gu, hidden)
        down = torch.bmm(hidden, w2)
        accum = torch.zeros(T, H, dtype=torch.float32, device=x.device)
        sol._ext.scatter_weighted(down, src, wts, valid, accum, k)
        return accum

    def shared_math():
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        g = torch.matmul(sx, model._w1s)
        h = nn.functional.silu(g[:, :I]) * g[:, I:]
        return torch.matmul(h, model._w2s)

    def forward_math():
        return model(x, ids, weights)

    stages = []
    for name, func in [('metadata_and_pack', lambda: geometry(x, ids, model)),
                       ('grouped_gate_down_scatter', routed_math),
                       ('shared_expert', shared_math), ('complete_forward', forward_math)]:
        ms = time_variant(func, [], shape_idx=4, variant=name, iters=15, warmup=10)
        stages.append({'stage': name, 'ms': float(ms)})
        print(json.dumps(stages[-1]), flush=True)
    out = Path('/kb/work/phase-t512-R12.json')
    out.write_text(json.dumps(stages, indent=2) + '\n')
    print('WROTE', out, flush=True)


if __name__ == '__main__':
    main()

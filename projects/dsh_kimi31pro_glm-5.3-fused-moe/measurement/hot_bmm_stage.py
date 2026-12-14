"""Isolate hot BMM, activation, and scatter contributions at T=512.

Same exact R12 batched shape. Separate use of frozen time_variant only for
debug attribution, never as a new global score. Inputs remain BF16 and weights
are identical to reference Model state; sums remain FP32 in the CUDA scatter.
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

spec = importlib.util.spec_from_file_location('hot_stage_r12', '/kb/work/r12/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)


def build():
    model = sol.Model(*reference.get_init_inputs()).cuda().eval()
    model.load_state_dict(state)
    model._prepare()
    reference.T = 512
    torch.manual_seed(2026)
    x, ids, weights = [v.cuda() for v in reference.get_inputs()]
    flat = ids.reshape(-1)
    C0 = torch.bincount(flat, minlength=model.E).to(torch.int32)
    active = torch.nonzero(C0, as_tuple=True)[0]
    counts = C0[active]
    order = torch.argsort(flat)
    M = int(((counts.max() + 15)//16 * 16).item())
    within = torch.arange(M, device=x.device, dtype=torch.int32).unsqueeze(0)
    valid = within < counts[:, None]
    safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
    offsets = (counts.cumsum(0) - counts).to(torch.int64)
    source = order[offsets[:, None] + safe]
    packed = x.index_select(0, source.reshape(-1) // model.top_k).reshape(active.numel(), M, model.H)
    return model, x, active, M, valid, source, packed, weights


def main():
    model, x, active, M, valid, source, packed, route_weights = build()
    w1, w2 = model._w1, model._w2
    I, T, H = model.I, x.shape[0], model.H
    geometry_summary = {'T': T, 'M_global': M, 'active_experts': active.numel(),
                        'gate_in': tuple(packed.shape), 'gate_w': tuple(w1.shape),
                        'down_w': tuple(w2.shape)}
    print(json.dumps(geometry_summary), flush=True)
    gu_shape = torch.bmm(packed, w1)
    shape_helper = torch.zeros_like(gu_shape[..., :I])
    down_shape = torch.bmm(shape_helper, w2)
    prefix = int(model.top_k)
    acc_shape = torch.zeros(T, H, dtype=torch.float32, device=x.device)
    stages = [
        ('gate_up_bmm_only', lambda: torch.bmm(packed, w1)),
        ('swiglu_only', lambda: sol._ext.swiglu(gu_shape, shape_helper)),
        ('down_bmm_only', lambda: torch.bmm(shape_helper, w2)),
        ('weighted_scatter_only', lambda: sol._ext.scatter_weighted(
            down_shape, source.reshape(-1), route_weights.reshape(-1),
            valid.reshape(-1), acc_shape, prefix)),
    ]
    results = [geometry_summary]
    for name, func in stages:
        ms = time_variant(func, [], shape_idx=4, variant=name, iters=15, warmup=10)
        results.append({'stage': name, 'ms': float(ms)})
        print(json.dumps(results[-1]), flush=True)
    Path('/kb/work/r12-bmm-segments-t512.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

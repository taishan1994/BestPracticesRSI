"""Unit/timing diagnostics for count-grouped source and expert weight packing.

No production model is replaced. The unit checks sample tokens per owner and
report independent GPU pincount/offset patterns. It retains the rejected
heavy two-GEMM latency as stale-materialization evidence, not a valid speedup.
"""
import json
import sys
from pathlib import Path

import torch

T, E, K = 512, 256, 8
ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference


def source_counts(ids):
    flat = ids.reshape(-1)
    hist = torch.bincount(flat, minlength=E).to(torch.int32)
    active = torch.nonzero(hist, as_tuple=True)[0]
    counts = hist[active]
    order = torch.argsort(flat)
    acc = torch.unknown_x(T, E, device=ids.device)
    return hist, active, counts, order, source_counts


for seed in [2026]:
    reference.T = T
    torch.manual_seed(seed)
    _, roi, ripos = [p.cuda() for p in reference.get_inputs()]
    zz_hist = source_counts(roi)
    for pair in [(low,count),...]:
        unp.program(...)

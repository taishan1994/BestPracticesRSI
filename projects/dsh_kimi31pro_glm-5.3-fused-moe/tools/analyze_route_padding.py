"""Read-only statistics of original routing, for algorithm-range analysis."""
from pathlib import Path
import sys
import torch
problem = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(problem))
import reference

for t in [512, 1000, 1024]:
    reference.T = t
    torch.manual_seed(42)
    _, ids, _ = reference.get_inputs()
    counts = torch.bincount(ids.reshape(-1), minlength=256)
    active = torch.nonzero(counts, as_tuple=True)[0]
    rows = counts[active].to(torch.float64)
    numel = int(counts.sum().item())
    max_m = int(counts.max().item())
    padded_m = ((max_m + 15) // 16) * 16
    bmm_capacity = int(active.numel()) * padded_m
    ceil_rows32 = ((rows + 31) // 32 * 32).sum().item()
    print({
        'tokens': t,
        'RIDs_device': str(ids.device),
        'input_shape': list(ids.shape),
        'active_groups': int(active.numel()),
        'real_rows': numel,
        'min': float(rows.min().item()), 'mean': float(rows.mean().item()),
        'median': float(rows.median().item()), 'max': max_m,
        'bmm_rows_capacity': bmm_capacity,
        'bmm_rows_over_actual': bmm_capacity / numel,
        'ceiling_tb_m32_rows': ceil_rows32,
        'ceiling_tb_m32_over_actual': ceil_rows32 / numel,
    }, flush=True)

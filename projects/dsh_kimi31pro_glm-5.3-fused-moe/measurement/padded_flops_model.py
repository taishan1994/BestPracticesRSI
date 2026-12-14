"""Analytic route cost from the frozen module without loading model weights."""
import sys
sys.path.insert(0, 'D:/github2/_kb_ref/benchmarks/cuda/problems-rtxpro6000/01_glm52_fused_moe')
import reference
import torch

for lanes in [16, 32, 64, 96, 128, 192, 256, 384]:
    total_flops = 0
    nbytes = 0
    for T in [1, 512, 1000, 4096, 4127, 8192]:
        reference.T = T
        torch.manual_seed(2026)
        ids = reference.get_inputs()[1]
        counts = torch.bincount(ids.reshape(-1), minlength=256)
        active = counts.nonzero().flatten()
        selected = counts[active]
        M = (selected.max().item() + lanes - 1) // lanes * lanes
        if T == 1 or M < 64:
            M_fixed = 16
        else:
            M_fixed = M
        padded = active.numel() * M
        total_flops += padded * (4 * 4096 * 2048 + 2 * 4096 * 2048)
        business = T * (8 + 1) * (4 * 4096 * 2048 + 2 * 4096 * 2048)
        print(f'lanes={lanes} T={T} padded_rows={padded} dense_eq={T*8} arithmetic_repetition={padded/(T*8):.3f}', flush=True)
    print('lane summary', lanes, total_flops/1e12, flush=True)

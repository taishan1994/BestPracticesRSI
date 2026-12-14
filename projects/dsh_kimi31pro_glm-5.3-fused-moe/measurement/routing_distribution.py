"""CPU-only routing distribution audit; no GPU timing or state mutation."""
import sys
sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
import torch
import reference
for T in [1, 512, 1000, 4096, 4127, 8192]:
    reference.T = T
    torch.manual_seed(2026)
    x, ids, w = reference.get_inputs()
    counts = torch.bincount(ids.flatten(), minlength=256)
    active = int((counts > 0).sum())
    maxc = int(counts.max())
    mean = float(counts.float().mean())
    print(f'T={T} active={active} max={maxc} mean={mean:.4f} padding_ratios=', end='')
    for lanes in [8, 16, 32, 64]:
        m = (maxc + lanes - 1) // lanes * lanes
        print(f'{lanes}:{active*m / counts.sum().item():.3f}', end=' ')
    print(flush=True)

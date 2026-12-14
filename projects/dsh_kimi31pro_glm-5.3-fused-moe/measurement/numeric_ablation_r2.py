"""Development-only R2 numeric ablation. It replaces hidden intermediates with
FP32 torch operations in a diagnostic copy, not in the candidate itself.
This test determines whether reference mismatch is caused by BF16 GEMM output,
SwiGLU output, or routing/layout. No pins, caches, timing or caller sensing.
"""
import importlib.util
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
import reference

candidate = importlib.util.spec_from_file_location('candidate', '/kb/work/r2/solution.py')
sol = importlib.util.module_from_spec(candidate); candidate.loader.exec_module(sol)

reference.T = 1
torch.manual_seed(9981)
ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(ref.state_dict())
torch.manual_seed(42)
x, ids, w = [t.cuda() for t in reference.get_inputs()]
model._prepare()
flat = ids.reshape(-1)
order = torch.argsort(flat)
active = torch.unique(flat)
counts = torch.bincount(flat, minlength=256).to(torch.int32)[active]
offsets = (torch.cumsum(counts, 0) - counts).to(torch.int64)
lanes = 16
_tiles = (counts + lanes - 1) // lanes
block_start = (torch.cumsum(_tiles, 0) - _tiles).to(torch.int32)
nblocks = int(block_start[-1] + _tiles[-1])
owners = torch.repeat_interleave(torch.arange(active.size(0), device=x.device, dtype=torch.int32), _tiles)
pos = block_start[owners] * lanes
mps = counts[owners]
packed = torch.empty(nblocks, lanes, 4096, device='cuda', dtype=torch.bfloat16)
sol._ext.pack(x, order, offsets, owners, pos, mps, packed, 8)
# Inspect the reconstructed hidden values independent of GEMM rounding.
print('pack exact', bool((packed[0, 0] == x[0]).all()), flush=True)
for fp32_gu in [False, True]:
    for bf16_hidden in [False, True]:
        gu = torch.bmm(packed, model._w1[active[owners]])
        if fp32_gu:
            gu = gu.float()
        hidden = (F.silu(gu[..., :2048]) * gu[..., 2048:])
        if bf16_hidden:
            hidden = hidden.bfloat16()
        down = torch.bmm(hidden, model._w2[active[owners]].float()).float()
        routed = torch.zeros(1, 4096, device='cuda', dtype=torch.float32)
        for row, source in enumerate(order):
            valid_count = int(mps[row // lanes])
            if row % lanes >= valid_count:
                continue
            flat_id = int(source)
            routed += down[row // lanes, row % lanes] * w.reshape(-1)[flat_id].float()
        sx = F.pad(x, (0, 0, 0, 15))
        gs = sx @ model._w1s
        h = F.silu(gs[:, :2048]) * gs[:, 2048:]
        if bf16_hidden:
            h = h.bfloat16()
        shared = h.float() @ model._w2s.float()
        out = routed + shared[0]
        a = ref(x, ids, w).float()
        diff = (a[0] - out).abs()
        bad = int((diff > .08 + .08 * a[0].abs()).sum())
        print(f'fp32_gu={fp32_gu} bf16_h={bf16_hidden} bad={bad} max={diff.max().item():.6f}', flush=True)

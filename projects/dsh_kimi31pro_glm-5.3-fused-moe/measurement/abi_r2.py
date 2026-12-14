"""Zero-heavy-weight CUDA host/dtype ABI smoke for the staged R2 extension.

The reference model is unnecessary for this interface test. A single routed
row at token 0 and one padding row are packed/scattered; a unit SwiGLU test
and merge also run before any expensive correctness differential.
"""
import importlib.util
import torch
from pathlib import Path

spec = importlib.util.spec_from_file_location('candidate', '/kb/work/r2/solution.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
x = torch.arange(4096, device='cuda', dtype=torch.bfloat16).view(1, -1)
order = torch.zeros(1, device='cuda', dtype=torch.int64)
offsets = torch.zeros(1, device='cuda', dtype=torch.int64)
owners = torch.zeros(1, device='cuda', dtype=torch.int32)
pos = torch.zeros(1, device='cuda', dtype=torch.int32)
counts = torch.ones(1, device='cuda', dtype=torch.int32)
packed = torch.full((1, 16, 4096), float('nan'), device='cuda', dtype=torch.bfloat16)
module._ext.pack(x, order, offsets, owners, pos, counts, packed, 8)
torch.cuda.synchronize()
assert torch.equal(packed[0, 0], x[0])
assert bool((packed[0, 1:] == 0).all())
gu = torch.tensor([[[1., 2., 3., 0.]]], device='cuda', dtype=torch.bfloat16)
h = torch.empty((1, 1, 2), device='cuda', dtype=torch.bfloat16)
module._ext.swiglu(gu, h)
down = torch.ones((1, 16, 4096), device='cuda', dtype=torch.bfloat16)
weights = torch.tensor([[[.25]]], device='cuda', dtype=torch.bfloat16)
accum = torch.zeros((1, 4096), device='cuda', dtype=torch.float32)
module._ext.scatter(down, order, offsets, owners, pos, counts, weights, accum, 8)
out = torch.empty_like(accum, dtype=torch.bfloat16)
module._ext.merge(out, accum, torch.zeros_like(accum, dtype=torch.bfloat16))
torch.cuda.synchronize()
assert torch.allclose(out.float(), torch.full_like(out.float(), .25))
print('CUDA ABI SMOKE PASS', flush=True)

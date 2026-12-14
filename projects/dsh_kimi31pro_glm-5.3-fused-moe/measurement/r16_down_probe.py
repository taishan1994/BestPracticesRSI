"""Isolated exact-cell test of R16 down's staged input weights.

Diagnostic only, using GPU6 nonprivileged. Not an official score or full model.
"""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

root = Path('/kb/work/r16')
build = root / '.build_r16'
build.mkdir(exist_ok=True)
ext = load(name='glm52_moe_r16', sources=[str(root / 'r16_fused.cu')],
           extra_cuda_cflags=['-O3', '-std=c++17'], build_directory=str(build))

H, I = 4096, 2048
hidden = torch.zeros(1, 16, I, dtype=torch.bfloat16, device='cuda')
w2 = torch.zeros(1, H, I, dtype=torch.bfloat16, device='cuda')
out = torch.zeros(1, 16, H, dtype=torch.bfloat16, device='cuda')
w2[0, 0, 0] = 1.0
w2[0, 1, 0] = 2.0
w2[0, 0, 1] = 3.0
hidden[0, 0, 0] = 2.0
hidden[0, 0, 1] = 4.0
ext.down(hidden, w2, out, 1)
torch.cuda.synchronize()
expected = hidden.float() @ w2[0].float().T
print('expected_first_channels', expected[0, :4].cpu(), flush=True)
print('candidate_first_channels', out[0, 0, :4].cpu(), flush=True)
print('max_abs_error', float((out[0].float() - expected).abs().max()), flush=True)

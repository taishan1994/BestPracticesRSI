"""Exact-cell R16 gate/up matrix diagnostic on GPU6.

Uses only trivial BF16 inputs and weights; no benchmark score is implied.
Validates the same col-major WMMA input fragments against torch.
"""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

root = Path('/kb/work/r16')
build = root / '.build_r16'
build.mkdir(exist_ok=True)
ext = load(name='glm52_moe_r16', sources=[str(root / 'r16_fused.cu')],
           extra_cuda_cflags=['-O3', '-std=c++17'], build_directory=str(build))

T, H, I = 16, 4096, 2048
x = torch.zeros(T, H, device='cuda', dtype=torch.bfloat16)
w1 = torch.zeros(1, 2 * I, H, device='cuda', dtype=torch.bfloat16)
source = torch.zeros(16, device='cuda', dtype=torch.int64)
valid = torch.ones(16, device='cuda', dtype=torch.bool)
gu = torch.zeros(1, 16, 2 * I, device='cuda', dtype=torch.bfloat16)
x[0, 0] = 2
x[0, 1] = 4
w1[0, 0, 0] = 1
w1[0, 1, 0] = 2
w1[0, 0, 1] = 3
ext.gate_up(x, w1, source, valid, gu, 1, 1)
torch.cuda.synchronize()
expected = x[source].float() @ w1[0].float().T
print('expected_top_left', expected[[0, 1], :4].cpu(), flush=True)
print('actual_top_left', gu[0, [0, 1], :4].cpu(), flush=True)
print('gu_max_error', float((gu[0].float() - expected).abs().max()), flush=True)

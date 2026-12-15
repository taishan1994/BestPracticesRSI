import torch
from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parents[2]
ext=load('glm52_mm_working',[str(p/'runs/c02/working_group.cu')],build_directory=str(p/'runs/c02/final-fast-build'),extra_cuda_cflags=['-O3'],extra_ldflags=['-lcublas'],verbose=True)
for n,M,K in [(8,4096,4096),(128,4096,2048),(1,4096,4096)]:
 x=(torch.randn(n,K,device='cuda')*.02).bfloat16();w=(torch.randn(M,K,device='cuda')*.02).bfloat16()
 y=ext.mm(x,w,M);ref=x.float()@w.float().T
 print('DIAG',M,K,n,(y.float()-ref.float()).abs().max().item(),y.float().abs().mean().item(),ref.float().abs().mean().item(),flush=True)

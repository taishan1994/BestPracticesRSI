from pathlib import Path
import torch
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parent
ext=load('glm52_single_group_test',sources=[str(root/'single_group.cu')],build_directory=str(root),extra_ldflags=['-lcublas'],extra_cuda_cflags=['-O3'],verbose=True)
for n in [1,64]:
 x=torch.randn(n,4096,device='cuda',dtype=torch.bfloat16);w=torch.randn(2048,4096,device='cuda',dtype=torch.bfloat16)
 y,=ext.single(x,w,1,0,0);r=x@w.T
 print('N',n,'ERROR',(y.float()-r.float()).abs().max().item(),flush=True)

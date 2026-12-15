import torch
from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent
ext=load('glm52_correct_api_v2',[str(p/'gemm_check.cu')],build_directory=str(p),extra_ldflags=['-lcublas'],verbose=True)
for m,k,n in [(4096,4096,1),(2048,4096,64),(4096,2048,128),(4096,2048,1),(4096,2048,2),(4096,2048,8)]:
 x=(torch.randn(n,k,device='cuda')*.02).bfloat16();w=(torch.randn(m,k,device='cuda')*.02).bfloat16()
 for grouped in [False,True]:
  y=ext.gemm(x,w,grouped);ref=x.float()@w.float().T
  d=(y.float()-ref).abs()
  print('grouped',grouped,'m',m,'k',k,'n',n,'diff',d.max().item(),'rms',torch.sqrt((d*d).mean()).item(),'outmean',y.float().abs().mean().item(),'refmean',ref.abs().mean().item(),flush=True)

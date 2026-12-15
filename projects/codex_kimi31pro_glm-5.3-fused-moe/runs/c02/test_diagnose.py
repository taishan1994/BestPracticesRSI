import torch
from torch.utils.cpp_extension import load
from pathlib import Path
p=Path(__file__).resolve().parent
ext=load('glm52_gemm_diagnose_v1',[str(p/'gemm_diagnose.cu')],build_directory=str(p),extra_ldflags=['-lcublas'],verbose=True)
x=torch.randn(16,4096,device='cuda',dtype=torch.bfloat16)
w=torch.randn(2048,4096,device='cuda',dtype=torch.bfloat16)
ref=x@w.T
print('REF',ref.float().abs().mean().item(),flush=True)
a,b=ext.direct(x,w)
torch.cuda.synchronize()
print('DIRECT_CNN',a.shape,a.float().abs().mean().item(),(a[:,:2048]-ref).float().abs().max().item(),flush=True)
print('TRANSPOSE',b.float().abs().mean().item(),(b-ref).float().abs().max().item(),flush=True)

import torch
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[2]
ext=load('glm52_grouped_v1',sources=[str(root/'kernels/glm52_fused_moe_grouped.cu')],build_directory=str(root/'runs/c02/final-fast-build'),extra_cuda_cflags=['-O3'],extra_ldflags=['-lcublas'],verbose=False)
torch.manual_seed(42)
for T in [1]:
 x=torch.randn((T,4096),device='cuda',dtype=torch.bfloat16);ids=torch.arange(8,device='cuda').reshape(1,8);w=torch.ones(8,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn_like(torch.empty((256,4096,4096),device='cuda',dtype=torch.bfloat16));w2=torch.randn((256,4096,2048),device='cuda',dtype=torch.bfloat16)
 y,r,o=ext.routed(x,ids,w1,w2)
 torch.cuda.synchronize()
 print('DOWN RAW ABSMAX',y.float().abs().max().item(),'SUM',y.float().abs().sum().item(),'OFFSET',o.cpu().tolist(),'ROUTE',r.cpu().tolist(),flush=True)
 for i,e in enumerate(ids[0]):
  gu=x@w1[e].T;h=ext.activate(gu);expected=h@w2[e].T
  print(i,e.item(), 'down_diff', (y[i]-expected[0]).abs().max().item(),'expected_mean',expected.float().abs().mean().item(),'preact',h.float().abs().mean().item(),flush=True)
 print('FINISH',flush=True)

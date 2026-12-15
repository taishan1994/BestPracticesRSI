import torch,sys
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[2]
ext=load('glm52_grouped_v1',sources=[str(root/'kernels/glm52_fused_moe_grouped.cu')],build_directory=str(root/'runs/c02/final-fast-build'),extra_ldflags=['-lcublas'],verbose=False)
T=1;torch.manual_seed(42)
x=torch.randn((T,4096),device='cuda',dtype=torch.bfloat16)
ids=torch.randint(0,256,(T,8),device='cuda')
w=torch.rand((T,8),device='cuda',dtype=torch.bfloat16)
w1=torch.randn((256,4096,4096),device='cuda',dtype=torch.bfloat16)
w2=torch.randn((256,4096,2048),device='cuda',dtype=torch.bfloat16)
down,route,offs=ext.routed(x,ids,w1,w2)
print('ids',ids,'routes',route,'offs',offs,flush=True)
print('offsets_end',offs[-1], 'nroute', route,flush=True)
ref=[]
for i in range(ids.numel()):
 e=ids.reshape(-1)[i]
 gu=x[0]@w1[e].T
 h=torch.nn.functional.silu(gu[:2048])*gu[2048:]
 ref.append(h@w2[e].T)
ref=torch.stack(ref)
print('ROUTE_INSPECT',route.cpu().tolist(),offs.cpu().tolist());print('Routed max diff', (down-ref).float().abs().max().item(),'down_absmean',down.float().abs().mean().item(),'ref_absmean',ref.float().abs().mean().item(),flush=True)
gu=x@w1[0].T;h=ext.activate(gu)
hs=h@w2[0].T
actual=ext.reduce_output(hs,down,route,w.reshape(-1))
refout=hs.float()+torch.zeros_like(hs).float().index_add(0,ids[0],ref.float()*w.reshape(-1,1).float())
print('Final max diff',(actual.float()-refout.bfloat16().float()).abs().max().item(),flush=True)
print('out means',actual.float().abs().mean().item(), refout.bfloat16().float().abs().mean().item(),flush=True)
print('direct_activ', (h-(torch.nn.functional.silu(gu[:2048])*gu[2048:])).float().abs().max().item(),flush=True)

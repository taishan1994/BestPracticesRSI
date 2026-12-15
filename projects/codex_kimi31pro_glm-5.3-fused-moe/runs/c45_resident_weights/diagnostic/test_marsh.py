import torch
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parent;m=_import_module_from_library('glm52_c45_unit_boundary_fixed',str(p/'boundary_build'),True)
for G,M,N,K in [(2,16,128,64),(2,16,128,128),(2,32,128,128)]:
 torch.manual_seed(G+K)
 x=torch.randn(G,M,K,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 e=x.float()@w.float().transpose(1,2)
 y=m.resident_matrix(x,w).float();d=(y-e).abs();print('ACTUAL_UNIT',G,M,N,K,'max',float(d.max()),'mean',float(d.mean()),flush=True)
 print('E first',e[0,0,0:4].tolist(),'Y first',y[0,0,0:4].tolist(),flush=True)

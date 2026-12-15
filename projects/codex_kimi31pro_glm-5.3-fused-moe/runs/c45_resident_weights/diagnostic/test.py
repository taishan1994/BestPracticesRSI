import torch
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parent
m=_import_module_from_library("glm52_c45_global",str(p/"global_build"),True)
for G,M,N,K in [(1,1,128,64),(2,16,128,64),(2,16,128,128),(2,21,128,128)]:
 torch.manual_seed(G+M+K)
 x=torch.randn(G,M,K,device="cuda",dtype=torch.bfloat16);w=torch.randn(G,N,K,device="cuda",dtype=torch.bfloat16)*.02
 y=m.resident_matrix(x,w).float();expected=x.float()@w.float().transpose(1,2)
 d=(y-expected).abs();print("CASE",G,M,N,K,"max",d.max().item(),"mean",d.mean().item(),"F",y[0,0,:8].tolist(),"E",expected[0,0,:8].tolist(),flush=True)

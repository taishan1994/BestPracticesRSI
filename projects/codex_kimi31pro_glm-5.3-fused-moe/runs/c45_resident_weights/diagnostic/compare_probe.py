import torch
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library, load
p=Path(__file__).resolve().parent
m=_import_module_from_library('glm52_c39_group',str(Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE/runs/c39_wmma_address/warp-owned-build')),True)
print('baseline imported',flush=True)
for G,M,N,K in [(1,1,128,64),(2,16,128,64),(2,16,128,128),(2,21,128,128)]:
 torch.manual_seed(G+M+K)
 x=torch.randn(G,M,K,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 y=m.group(x,w,M).float();expected=x.float()@w.float().transpose(1,2)
 diff=(y-expected).abs();print('CASE',G,M,N,K,float(diff.max()),float(diff.mean()),flush=True)

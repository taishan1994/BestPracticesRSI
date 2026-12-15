from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
n=_import_module_from_library('glm52_c39_wmma_address',str(Path(__file__).parent/'build'),True)
for G in [1,2,3]:
 for N in [64,128,256]:
  torch.manual_seed(131)
  x=torch.randn(G,1,128,device='cuda',dtype=torch.bfloat16)
  w=torch.randn(G,N,128,device='cuda',dtype=torch.bfloat16)*.02
  expect=x.float()@w.float().transpose(1,2);act=n.group(x,w,1)
  d=(act-expect).abs()
  print(G,N,float(d.max()),'by expert',d.amax(-1).flatten().tolist(),flush=True)
  print('by 16 tiles',d.amax(1).view(G,-1,16).amax(-1).tolist(),flush=True)

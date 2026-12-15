from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
n=_import_module_from_library('glm52_c39_warp_owned',str(Path(__file__).parent/'warp-owned-build'),True)
for G in [8,16,32,64,128,256]:
 torch.manual_seed(2048);x=torch.randn(G,16,2048,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 y=n.group(x,w,16).float();e=x.float()@w.float().transpose(1,2);d=(y-e).abs()
 stage=d.amax(2).amax(1);print('CASE',G,'max',d.max().item(),'bad experts',torch.where(stage>.02)[0].tolist(),flush=True)
 if G==256:
  print('BAD BLOCK',torch.where((d>.02)[0].any(0))[0][:35].tolist(),'example',y[0,0,1400:1410].tolist(),e[0,0,1400:1410].tolist(),flush=True)
 del y,e,x,w

from pathlib import Path
import torch, statistics
from torch.utils.cpp_extension import _import_module_from_library

native=_import_module_from_library('glm52_c39_wmma_address',str(Path(__file__).parent/'build'),True)
for G,rows,N,K in [(3,1,128,128),(3,1,8192,128),(3,16,8192,2048),(7,16,512,1024),(7,15,640,1024),(8,16,4096,4096)]:
 torch.manual_seed(K+G)
 x=torch.randn(G,rows,K,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 expect=x.float()@w.float().transpose(1,2)
 actual=native.group(x,w,rows).float()
 diff=(actual-expect).abs()
 print('WMMA_NUMERIC',G,rows,N,K,float(diff.max()),float(diff.mean()),flush=True)
 if G==3:
  print('bs',diff.view(N//128,128,-1).amax(dim=(-1,-2)).tolist(),flush=True)
  print('EXPECT',expect[0,0,:16].tolist(),flush=True)
  print('ACTUAL',actual[0,0,:16].tolist(),flush=True)
 assert torch.isfinite(actual).all()
 assert torch.allclose(actual,expect,atol=.02,rtol=.02)
 assert torch.isfinite(expect).all()
 for _ in range(10):native.group(x,w,rows)
 times=[]
 for _ in range(15):
  torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();native.group(x,w,rows);b.record();b.synchronize();times.append(a.elapsed_time(b))
 print('WMMA_TIME',G,rows,N,K,statistics.median(times),flush=True)

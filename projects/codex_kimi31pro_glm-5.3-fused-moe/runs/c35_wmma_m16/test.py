from pathlib import Path
import torch, statistics
from torch.utils.cpp_extension import _import_module_from_library

native=_import_module_from_library('glm52_wmma_m16',str(Path(__file__).parent/'build'),True)
for G,rows,N,K in [(3,1,64,128),(7,16,512,1024),(7,15,640,1024),(8,16,4096,4096)]:
 torch.manual_seed(K+G)
 x=torch.randn(G,rows,K,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 expect=x.float()@w.float().transpose(1,2)
 actual=native.group(x,w,rows).float()
 diff=(actual-expect).abs()
 print('WMMA_NUMERIC',G,rows,N,K,float(diff.max()),float(diff.mean()),flush=True)
 assert torch.isfinite(actual).all()
 assert torch.allclose(actual,expect,atol=.08,rtol=.08)
 for _ in range(10):native.group(x,w,rows)
 times=[]
 for _ in range(15):
  torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();native.group(x,w,rows);b.record();b.synchronize();times.append(a.elapsed_time(b))
 print('WMMA_TIME',G,rows,N,K,statistics.median(times),flush=True)

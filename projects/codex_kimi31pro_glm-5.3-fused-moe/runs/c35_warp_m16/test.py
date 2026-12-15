from pathlib import Path
import statistics
import torch
from torch.utils.cpp_extension import _import_module_from_library

native=_import_module_from_library('glm52_c35_warp_m16',str(Path(__file__).parent/'build'),True)
for G,rows,out,K in [(3,1,64,128),(7,16,512,1024),(256,16,4096,4096)]:
 torch.manual_seed(G+rows+K)
 x=torch.randn(G,rows,K,dtype=torch.bfloat16,device='cuda')
 weight=torch.randn(G,out,K,dtype=torch.bfloat16,device='cuda')*.02
 expect=x.float() @ weight.float().transpose(1,2)
 actual=native.grouped(x.reshape(-1,K),weight,rows).reshape(G,rows,out)
 d=(actual.float()-expect).abs()
 print('NUMERIC',G,rows,out,K,float(d.max()),float(d.mean()),flush=True)
 assert torch.isfinite(actual).all()
 assert torch.allclose(actual.float(),expect,atol=.08,rtol=.08)
 times=[]
 for _ in range(10):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();native.grouped(x.reshape(-1,K),weight,rows),b.record();b.synchronize();times.append(a.elapsed_time(b))
 times=[]
 for _ in range(15):
  flush=torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();native.grouped(x.reshape(-1,K),weight,rows);b.record();b.synchronize();times.append(a.elapsed_time(b))
 print('TIME',statistics.median(times),'events',times,flush=True)

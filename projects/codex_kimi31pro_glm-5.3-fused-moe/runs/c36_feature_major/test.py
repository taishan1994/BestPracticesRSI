from pathlib import Path
import statistics
import torch
from torch.utils.cpp_extension import _import_module_from_library

ext=_import_module_from_library('glm52_feature_major',str(Path(__file__).parent/'build'),True)
for rows,N,K in [(1,4096,4096),(3,64,128),(16,4096,4096),(16,4096,2048),(64,4096,4096),(128,4096,4096)]:
 torch.manual_seed(rows+N+K)
 x=torch.randn(rows,K,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)*.02
 out=ext.feature_major(x,w)
 expected=x.float()@w.float().t()
 diff=(out.float()-expected.t()).abs()
 print('NUMERIC',rows,N,K,float(diff.max()),float(diff.mean()),flush=True)
 assert torch.allclose(out.float(),expected.t(),atol=.05,rtol=.025)
 for _ in range(10):ext.feature_major(x,w)
 times=[]
 for _ in range(15):
  torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();ext.feature_major(x,w);b.record();b.synchronize();times.append(a.elapsed_time(b))
 print('TIME',rows,N,K,statistics.median(times),flush=True)

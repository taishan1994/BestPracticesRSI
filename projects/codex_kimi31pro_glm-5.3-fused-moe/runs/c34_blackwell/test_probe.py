from pathlib import Path
import statistics
import torch
from torch.utils.cpp_extension import _import_module_from_library

ex=_import_module_from_library('glm52_c34_blackwell',str(Path(__file__).parent/'build'),True)
for M,N,K in [(1,16,64),(33,128,1024),(127,2048,2048),(1,4096,4096),(16,4096,4096)]:
 torch.manual_seed(M+N+K)
 x=torch.randn(M,K,dtype=torch.bfloat16,device='cuda')
 w=torch.randn(N,K,dtype=torch.bfloat16,device='cuda')*0.02
 expected=x.float() @ w.float().t()
 y=ex.probe(x,w).float()
 print('NUMERIC',M,N,K,float((expected-y).abs().max()),float((expected-y).abs().mean()),flush=True)
 assert torch.allclose(expected,y,atol=.01,rtol=.02)
 events=[]
 for _ in range(15):
  torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();ex.probe(x,w);b.record();b.synchronize();events.append(a.elapsed_time(b))
 print('NATIVE_TIME',M,N,K,statistics.median(events),flush=True)

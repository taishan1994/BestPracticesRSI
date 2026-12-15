import torch, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
old=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'runs/c18_cublas_grouped/build'),True)
new=_import_module_from_library('glm52_c43_async_wmma',str(p/'runs/c43_async_wmma/build'),True)
for G,M,N,K in [(256,16,4096,2048),(256,16,4096,4096),(256,8,8192,4096),(8,16,4096,2048),(8,16,4096,4096)]:
 torch.manual_seed(K)
 x=torch.randn(G,M,K,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 expected=x.float()@w.float().T if False else x.float()@w.float().transpose(1,2)
 got=new.group(x,w,M).float();delta=(expected-got).abs();print('NUMERIC',G,M,N,K,float(delta.max()),float(delta.mean()),flush=True)
 assert torch.allclose(got,expected,atol=.02,rtol=.02)
 for alias in [old,new]:
  if alias is old:
   # A materialized grouped multi-expert call uses exact inputs and W.
   xx=x.reshape(G*M,K).contiguous();yy=torch.empty(G*M,N,device='cuda',dtype=torch.bfloat16)
  # Compare a one-expert grouped call against true matrix for the API/temporal dimension.
  def call():
   if alias is new: return new.group(x,w,M)
   return old.forward_blas(x, torch.arange(G*M,device='cuda',dtype=torch.int32),torch.tensor([M]*G,device='cpu',dtype=torch.int32),torch.ones(G*M,device='cuda',dtype=torch.bfloat16),w,w,w[:1],w[:1]) if False else old.gemm_blas(x[0],w[0])
  for _ in range(10):call()
  ts=[]
  for _ in range(15):
   flush=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);flush.zero_();torch.cuda.synchronize()
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();r=call();b.record();b.synchronize();ts.append(a.elapsed_time(b))
  print('TIME',G,M,N,K,'OneExpertGrouped' if alias is old else 'All256',statistics.median(ts),flush=True)
  del r
 del x,w,expected,got,delta;torch.cuda.empty_cache()

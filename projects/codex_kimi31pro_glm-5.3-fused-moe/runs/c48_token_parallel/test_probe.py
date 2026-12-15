import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parent
m=_import_module_from_library(os.environ.get('C48_LIB','glm52_c48_row_reuse'),str(p/'build'),True)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
for M,N,K in [(1,4096,4096),(8,4096,4096),(16,4096,4096),(16,4096,2048),(32,4096,4096),(386,4096,4096),(386,4096,2048),(512,4096,4096)]:
 torch.manual_seed(4800+M+K)
 x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16)
 w=(torch.randn(N,K,device='cuda',dtype=torch.bfloat16)*.02).bfloat16()
 y=m.row_reuse(x,w);ref=m.gemm_blas(x,w)
 delta=(y-ref.float()).abs();bad=(delta>.08+.08*ref.float().abs()).sum().item()
 print('NUMERIC',M,N,K,'max',delta.max().item(),'bad',bad,flush=True);assert not bad
 for name,fun in [('row_reuse',lambda:m.row_reuse(x,w)),('cuBLAS',lambda:m.gemm_blas(x,w))]:
  for _ in range(10):fun()
  ts=[]
  for _ in range(15):
   flush.zero_();torch.cuda.synchronize()
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fun();b.record();b.synchronize();ts.append(a.elapsed_time(b))
  assert out.sum().isfinite()
  ms=statistics.median(ts)
  print('TIME',M,N,K,name,'ms',ms,'effective_GBps',N*K*2/(ms*1e6),'TFLOPs',M*N*K*2/(ms*1e9),flush=True)

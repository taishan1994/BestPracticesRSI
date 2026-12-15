import torch, time, statistics, sys
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
from math import log, exp
P=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
old=_import_module_from_library('glm52_c18_cublas_grouped',str(P/'runs/c18_cublas_grouped/build'),True)
new=_import_module_from_library('glm52_c18_cublas_grouped',str(P/'runs/c18_cublas_grouped/build'),True)
print('REAL GPU',torch.cuda.get_device_name(),flush=True)
for T in [1,512,1024,4096]:
 torch.manual_seed(20261213+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 logits=torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda')
 vals,ids=torch.topk(logits,k=8,dim=-1)
 weights=torch.softmax(vals,-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
 args=(x,ordered.to(torch.int32).contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 with torch.no_grad():yy=old.forward_blas(*args)
 delta=(yy.float()-new.forward_blas(*args).float()).abs()
 tol=.08+.08*yy.float().abs()
 assert (delta<=tol).all(),(T,float(delta.max()))
 print('NUMERIC',T,float(delta.max()),float(delta.mean()),int((delta>tol).sum()),flush=True)
 for mod in [old,new]:
  med=[]
  for _ in range(15):
   flush=torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();mod.forward_blas(*args);b.record();b.synchronize();med.append(a.elapsed_time(b))
  tf=T*9*6*4096*2048/(statistics.median(med)*1e9)
  print('RESULT',T, 'c15_batched' if mod is old else 'c17_host_plan',statistics.median(med),flush=True)
 del x,w1,w2,s1,s2,args,yy
 torch.cuda.empty_cache()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for T in [1,512,1024,4096]:
 continue
 mod = new
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 logits=torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda')
 vals,ids=torch.topk(logits,k=8,dim=-1);weights=torch.softmax(vals,-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
 args=(x,ordered.to(torch.int32).contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 mod.forward_blas(*args);torch.cuda.synchronize();mod.forward_blas(*args);torch.cuda.synchronize()
 del x,w1,w2,s1,s2,args
 torch.cuda.empty_cache()
torch.cuda.cudart().cudaProfilerStop()
# Matrix-only NCU profiling: completed warmups above are not timed targets.
torch.cuda.synchronize()
for T in [int(__import__('os').environ.get('PROBE_T','512'))]:
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 vals,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),k=8,dim=-1)
 weights=torch.softmax(vals,-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
 args=(x,ordered.to(torch.int32).contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 mod.forward_blas(*args)

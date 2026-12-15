import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c51_count_bucket_native',str(p/'c51_count_bucket_native/build'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(mod,call):
 for _ in range(10):call()
 values=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize()
  e=torch.cuda.Event(True);f=torch.cuda.Event(True)
  e.record();out=call();f.record();f.synchronize();assert out.float().isfinite().all()
  values.append(e.elapsed_time(f))
 return statistics.median(values)
for T in [512,1000,2048,4096,8192]:
 torch.manual_seed(20261213+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 vals,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
 weights=torch.softmax(vals,-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[ordered],minlength=256).int().cpu()
 args=(x,ordered.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=a.forward(*args)
 for span in [0,4,16,0,16,0,16]:
  b.set_group_bucket_span(span)
  pre=b.forward(*args)
  assert torch.equal(expected,pre),(T,span,'firstcall')
  name='parentC50' if not span else f'C51_span{span}'
  print('NUMERIC',name,T,'bitwise true',flush=True)
  ms=timed(b,lambda:b.forward(*args))
  print('TIME',name,T,ms,flush=True)
 b.set_group_bucket_span(0)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c52_silu_vector',str(p/'c52_vectorized_reduction/build-silu'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(fn):
 for _ in range(10):fn()
 times=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize();e=torch.cuda.Event(True);f=torch.cuda.Event(True)
  e.record();out=fn();f.record();f.synchronize();assert out.float().isfinite().all()
  times.append(e.elapsed_time(f))
 return statistics.median(times)
for T in [512,1000,2048,4096,4127,8192]:
 torch.manual_seed(20261213+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 values,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
 weights=torch.softmax(values,-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[ordered],minlength=256).int().cpu()
 args=(x,ordered.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=a.forward(*args);actual=b.forward(*args)
 delta=(expected.float()-actual.float()).abs();bad=int((delta>.08+.08*expected.float().abs()).sum())
 assert torch.equal(expected,actual),(T,delta.max().item(),bad)
 print('NUMERIC',T,'bitwise','max',float(delta.max()),'bad',bad,flush=True)
 if T in (512,8192):
  cnt=torch.tensor([T*8]+[0]*255,dtype=torch.int32)
  cargs=list(args);cargs[2]=cnt
  expected=a.forward(*cargs);actual=b.forward(*cargs)
  print('CONCENTRATED',T,'bitwise',torch.equal(expected,actual),flush=True);assert torch.equal(expected,actual)
 ms=timed(lambda:b.forward(*args))
 print('TIME',T,ms,flush=True)
 del x,w1,w2,s1,s2,args
 torch.cuda.empty_cache()

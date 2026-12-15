"""C47 full-MoE screening only; never changes the official evaluator or score."""
import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'c18_cublas_grouped/build'),True)
b=_import_module_from_library('glm52_c47_full_screen',str(p/'c47_k_outer_packed/full-build'),True)
b.c43_enable(0)
flush=torch.empty(128*1024*1024//4,dtype=torch.float32,device='cuda')
def timed(fn,args):
 for _ in range(10):fn(*args)
 out=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize()
  start=torch.cuda.Event(True);end=torch.cuda.Event(True)
  start.record();fn(*args);end.record();end.synchronize();out.append(start.elapsed_time(end))
 return statistics.median(out)
for T in [512,1000,2048,4096,8192]:
 torch.manual_seed(20261214+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
 weights=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16()
 order=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 args=(x,order.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 with torch.no_grad():
  expected=a.forward_blas(*args)
  b.c43_enable(0);control=b.forward(*args)
  assert torch.equal(expected,control),('parent wrapper changed',T)
  b.c43_enable(1);actual=b.forward(*args)
  d=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
  print('NUMERIC',T,'max',d.max().item(),'bad',int((d>tol).sum()),
        'max_expert_rows',int(counts.max()),'total_routes',int(counts.sum()),flush=True)
  assert not (d>tol).any()
  b.c43_enable(0);t0=timed(b.forward,args)
  b.c43_enable(1);t1=timed(b.forward,args)
  b.c43_enable(0);t0again=timed(b.forward,args)
 print('TIME',T,'C18_control',t0,'C47_staged',t1,'C18_control_repeat',t0again,'ratio',t0/t1,flush=True)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

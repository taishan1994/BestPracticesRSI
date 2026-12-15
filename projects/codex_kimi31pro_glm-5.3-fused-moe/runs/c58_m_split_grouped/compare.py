import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).parent
parent=_import_module_from_library('glm52_c50_shared_overlap',str(p.parent/'c50_shared_overlap/build'),True)
cand=_import_module_from_library('glm52_c58_m_split_grouped',str(p/'build'),True)
parent.shared_toggle(1);cand.shared_toggle(1)
flush=torch.empty(32*1024*1024,device='cuda',dtype=torch.float32)
def timed(fn):
 for _ in range(8): fn()
 values=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize()
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();y=fn();b.record();b.synchronize()
  assert y.isfinite().all();values.append(a.elapsed_time(b))
 return statistics.median(values)
for T in [512,1000,2048,4096,4127,8192]:
 torch.manual_seed(20261214+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 v,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
 w=torch.softmax(v,-1).bfloat16();order=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 args=(x,order.int().contiguous(),counts,w.reshape(-1).contiguous(),w1,w2,s1,s2)
 ref=parent.forward(*args)
 for cap in [0,32,64,96,128]:
  cand.c58_set_slice_rows(cap);y=cand.forward(*args)
  diff=(y.float()-ref.float()).abs();bad=int((diff>.08+.08*ref.float().abs()).sum())
  print('NUMERIC',T,'cap',cap,'max',float(diff.max()),'bad',bad,'finite',bool(y.isfinite().all()),flush=True)
  assert not bad
  print('TIME',T,'cap',cap,'ms',timed(lambda:cand.forward(*args)),flush=True)
 print('PARENT',T,'ms',timed(lambda:parent.forward(*args)),flush=True)
 del x,w1,w2,s1,s2,args,ref;torch.cuda.empty_cache()

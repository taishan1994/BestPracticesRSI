import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.getenv('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).parent.parent
a=_import_module_from_library('glm52_c50_shared_overlap',str(p.parent/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c59_n_slice_native',str(p/'build'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(fn):
 for _ in range(10):fn()
 values=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize();e=torch.cuda.Event(True);f=torch.cuda.Event(True);e.record();o=fn();f.record();f.synchronize();o.float().sum();values.append(e.elapsed_time(f))
 return statistics.median(values),values
for T in [8192,4096]:
 torch.manual_seed(20261214+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16);w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 v,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1);weights=torch.softmax(v,-1).bfloat16();ordered=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1)[ordered],minlength=256).int().cpu()
 args=(x,ordered.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 ref=a.forward(*args)
 for mode in [0,256,0,256,0,256]:
  b.c59_set_n_width(mode); got=b.forward(*args);err=(got.float()-ref.float()).abs();assert not int((err>.08+.08*ref.float().abs()).sum())
  time,vs=timed(lambda:b.forward(*args));print('ROUND',T,'mode',mode,'bitwise',torch.equal(ref,got),'median_ms',time,'samples',vs,'rows_minmax',int(counts[counts>0].min()),int(counts.max()),'fullncounts',int((counts>=256).sum()),flush=True)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

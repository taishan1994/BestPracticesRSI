import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.getenv('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
root=Path(__file__).parent
a=_import_module_from_library('glm52_c50_shared_overlap',str(root.parent/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c61_adaptive_n256',str(root/'build_corrected'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(fn):
 for _ in range(8):fn()
 out=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize();e=torch.cuda.Event(True);f=torch.cuda.Event(True);e.record();y=fn();f.record();f.synchronize();assert y.isfinite().all();out.append(e.elapsed_time(f))
 return statistics.median(out)
for T in [8192,4096]:
 torch.manual_seed(20261214+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16);w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 v,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1);w=torch.softmax(v,-1).bfloat16();order=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu();args=(x,order.int().contiguous(),counts,w.reshape(-1).contiguous(),w1,w2,s1,s2)
 ref=a.forward(*args)
 for cap in [0,192,256,288,320,384]:
  b.c61_set_n_width(256);b.c61_set_slice_rows(cap);got=b.forward(*args);d=(got.float()-ref.float()).abs();bad=int((d>.08+.08*ref.float().abs()).sum())
  print('NUMERIC',T,'cap',cap,'max',float(d.max()),'bad',bad,'repeat',torch.equal(b.forward(*args),got),flush=True)
  assert not bad
  print('TIME',T,'cap',cap,'ms',timed(lambda:b.forward(*args)),flush=True)
 print('TIME',T,'parent ms',timed(lambda:a.forward(*args)),flush=True)
 del x,w1,w2,s1,s2,ref,args;torch.cuda.empty_cache()

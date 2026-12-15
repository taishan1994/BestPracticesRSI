import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c54_split_gate_up',str(p/'c54_split_gate_up_native/build'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(fn,args):
 for _ in range(10):fn(*args)
 result=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize()
  u=torch.cuda.Event(True);v=torch.cuda.Event(True)
  u.record();out=fn(*args);v.record();v.synchronize()
  assert out.float().isfinite().all()
  result.append(u.elapsed_time(v))
 return statistics.median(result)
for T in [512,1000,2048,4096,8192]:
 torch.manual_seed(8021+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 v,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
 weights=torch.softmax(v,-1).bfloat16();order=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 args=(x,order.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=a.forward(*args)
 b.set_split_w1(1); candidate=b.forward(*args)
 d=(expected.float()-candidate.float()).abs();bad=int((d>.08+.08*expected.float().abs()).sum())
 print('NUMERIC',T,'max',float(d.max()),'bad',bad,flush=True)
 assert not bad,(T,'splitNumerics')
 for mode in [0,1,0,1]:
  b.set_split_w1(mode); actual=b.forward(*args)
  d=(expected.float()-actual.float()).abs()
  assert (d<=.08+.08*expected.float().abs()).all(),(T,mode)
  print('TIME',T,'default' if mode==0 else 'split',timed(b.forward,args),flush=True)
 if T in [512,8192]:
  cc=args[:];cc[2]=torch.tensor([T*8]+[0]*255,dtype=torch.int32)
  expected=a.forward(*cc)
  for span in [0,1]:
   b.set_split_w1(span); actual=b.forward(*cc); diff=(expected.float()-actual.float()).abs()
   bad=int((diff>.08+.08*expected.float().abs()).sum())
   print('CONCENTRATED',T,span,'max',float(diff.max()),'bad',bad,flush=True)
   assert not bad
 b.set_split_w1(0)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

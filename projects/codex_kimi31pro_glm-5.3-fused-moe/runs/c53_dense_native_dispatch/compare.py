import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c53_dense_native_dispatch',str(p/'c53_dense_native_dispatch/build'),True)
a.shared_toggle(1);b.shared_toggle(1)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timed(fn,args):
 for _ in range(10):fn(*args)
 ts=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize();w=torch.cuda.Event(True);z=torch.cuda.Event(True)
  w.record();out=fn(*args);z.record();z.synchronize();assert out.float().isfinite().all()
  ts.append(w.elapsed_time(z))
 return statistics.median(ts)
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
 actual=b.forward(*args)
 tol=(expected.float()-actual.float()).abs(); bad=(tol>.08+.08*expected.float().abs()).sum(); print("NUMERIC",T,"max",float(tol.max()),"bad",int(bad),flush=True); assert not bad,T
 for name,mode in [('C50grouped',0),('C53denseNative',1),('C50after',0),('C53denseNativeAgain',1)]:
  b.set_dense_native_dispatch(mode);actual=b.forward(*args);ed=(expected.float()-actual.float()).abs();bad=int((ed>.08+.08*expected.float().abs()).sum());assert not bad,(T,mode,ed.max().item(),bad)
  print('TIME',T,name,'ms',timed(b.forward,args),flush=True)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

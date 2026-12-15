import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda3744f90b' if False else os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c40_official',str(p/'c40_decode_vector/pristine'),True)
b=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b.shared_toggle(0)
flush=torch.empty(32*1024*1024,device='cuda',dtype=torch.float32)
def time_it(call):
 for _ in range(10):call()
 times=[]
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize()
  e=torch.cuda.Event(True);f=torch.cuda.Event(True)
  e.record(); out=call(); f.record();f.synchronize()
  assert out.float().isfinite().all()
  times.append(e.elapsed_time(f))
 return statistics.median(times)
for T in [512,1000,2048,4096,4127,8192]:
 torch.manual_seed(20261214+T)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
 weight=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16()
 order=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 args=(x,order.int().contiguous(),counts,weight.reshape(-1).contiguous(),w1,w2,s1,s2)
 ref=a.forward_blas(*args)
 candidate=b.forward(*args)
 assert torch.equal(ref,candidate),('C50 wrapper off mismatch',T)
 b.shared_toggle(1);c50=b.forward(*args)
 print('NUMERIC',T,'bitwise',torch.equal(ref,c50),'max',float((ref.float()-c50.float()).abs().max()),'max_expert_rows',int(counts.max()),flush=True)
 assert torch.equal(ref,c50),('C50 first-call mismatch',T)
 b.shared_toggle(0);t0=time_it(lambda:b.forward(*args))
 b.shared_toggle(1);t1=time_it(lambda:b.forward(*args))
 b.shared_toggle(0);t0again=time_it(lambda:b.forward(*args))
 print('TIME',T,'C50_off',t0,'C50_overlap',t1,'C50_off_repeat',t0again,'ratio',t0/t1,flush=True)
 b.shared_toggle(0)
 del x,w1,w2,s1,s2,args,ref,candidate,c50;torch.cuda.empty_cache()

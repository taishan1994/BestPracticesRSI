from pathlib import Path
import torch, statistics
from torch.utils.cpp_extension import _import_module_from_library
P=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
old=_import_module_from_library('glm52_c18_cublas_grouped',str(P/'runs/c18_cublas_grouped/build'),True)
new=_import_module_from_library('glm52_c42_parent_control',str(P/'runs/c42_two_chunk/parent_control/build'),True)
print('REAL GPU',torch.cuda.get_device_name(),flush=True)
for T in [4096,8192,8192]:
 torch.manual_seed(20261213+T);x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
 wt=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincb(ids.reshape(-1)[ordered],minlength=256).int().cpu() if False else torch.bincount(ids.reshape(-1)[ordered],minlength=256).int().cpu()
 args=(x,ordered.int().contiguous(),counts,wt.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=old.forward_blas(*args)
 for split in [1,2,2]:
  actual=(new.set_dispatch(split) or new.forward_blas(*args));pre_diff=(expected.float()-actual.float()).abs()
  print('INITIAL_BEFORE_AB',T,split,float(pre_diff.max()),torch.isfinite(actual).all().item(),flush=True)
 if False:
  trace=torch.topk(pre_diff.flatten(),20)
  print('DIFF', (expected.float()-actual.float()).abs().max().item(),expected.float().abs().mean().item(),actual.float().abs().mean().item(),torch.isnan(actual).any().item(),flush=True)
  for seed in [0,2027,2028]:
   y2=old.forward_blas(*args)
   z2=(new.set_dispatch(split) or new.forward_blas(*args))
   print('REPEAT',seed,float((y2.float()-z2.float()).abs().max()),float((y2.float()-expected.float()).abs().max()),flush=True)
 for split in [1,2,2]:
  actual=(new.set_dispatch(split) or new.forward_blas(*args));diff=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
  print('NUMERIC',T,split,float(diff.max()),int((diff>tol).sum()),flush=True)
  assert (diff<=tol).all()
  for name,call in [('parent',lambda:old.forward_blas(*args)),('C42',lambda:(new.set_dispatch(split) or new.forward_blas(*args)))]:
   for _ in range(10):call()
   series=[]
   for _ in range(15):
    z=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);z.zero_();torch.cuda.synchronize()
    s=torch.cuda.Event(True);e=torch.cuda.Event(True);s.record();call();e.record();e.synchronize();series.append(s.elapsed_time(e))
   print('TIME',T,split,name,statistics.median(series),series,flush=True)
 del x,w1,w2,s1,s2,args,expected;torch.cuda.empty_cache()

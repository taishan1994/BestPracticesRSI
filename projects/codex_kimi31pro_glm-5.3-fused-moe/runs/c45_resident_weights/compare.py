import torch,statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
P=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
a=_import_module_from_library('glm52_c18_cublas_grouped',str(P/'runs/c18_cublas_grouped/build'),True)
b=_import_module_from_library('glm52_c45_layout_natural',str(P/'runs/c45_resident_weights/natural-build'),True)
for T in [512,1000,2048,4096,8192]:
 torch.manual_seed(20261213+T);x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16);w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
 wt=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16();ordered=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1)[ordered],minlength=256).int().cpu()
 args=(x,ordered.int().contiguous(),counts,wt.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=a.forward_blas(*args);b.c43_enable(0)
 print('BASELINE_IDENTITY',T,float((expected.float()-b.forward_blas(*args).float()).abs().max()),flush=True)
 for tc in [0,1,1,0]:
  b.c43_enable(tc);actual=b.forward_blas(*args);d=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
  print('NUMERIC',T,tc,float(d.max()),float(expected.float().abs().mean()-actual.float().abs().mean()),int((d>tol).sum()),flush=True)
  assert (d<=tol).all()
  label='cuBLAS' if not tc else 'resident_weights'
  for _ in range(10):b.forward_blas(*args)
  times=[]
  for i in range(15):
   tt=torch.empty(128*1024*1024//4,dtype=torch.float32,device='cuda');tt.zero_();torch.cuda.synchronize();u=torch.cuda.Event(True);v=torch.cuda.Event(True);u.record();b.forward_blas(*args);v.record();v.synchronize();times.append(u.elapsed_time(v))
  print('TIME',T,tc,label,statistics.median(times),flush=True)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

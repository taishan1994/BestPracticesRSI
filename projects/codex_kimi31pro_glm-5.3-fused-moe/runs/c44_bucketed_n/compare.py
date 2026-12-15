import torch, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
a=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'runs/c18_cublas_grouped/build'),True)
b=_import_module_from_library('glm52_c44_bucket_stable',str(p/'runs/c44_bucketed_n/bucket_stable'),True)
for T in [512,1000,2048,4096,8192]:
 torch.manual_seed(20261300+T);x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02;s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
 vals,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
 wt=torch.softmax(vals,-1).bfloat16();order=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 args=(x,order.int().contiguous(),counts,wt.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=a.forward_blas(*args);actual=b.forward_blas(*args);delta=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
 print('NUMERIC',T,float(delta.max()),float(delta.mean()),int((delta>tol).sum()),flush=True)
 assert (delta<=tol).all()
 # concentrated expert, all tokens share same expert count T*8, must keep full C.
 targeted=list(args);targeted[2]=torch.tensor([T*8]+[0]*255,device='cpu',dtype=torch.int32)
 actual=b.forward_blas(*targeted);expected=a.forward_blas(*targeted);delta=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
 print('CONCENTRATED',T,float(delta.max()),int((delta>tol).sum()),flush=True)
 assert (delta<=tol).all()
 for name,fun in [('C18',lambda:a.forward_blas(*args)),('C44',lambda:b.forward_blas(*args))]:
  for _ in range(10):fun()
  ts=[]
  for _ in range(15):
   z=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);z.zero_();torch.cuda.synchronize();e=torch.cuda.Event(True);f=torch.cuda.Event(True);e.record();fun();f.record();f.synchronize();ts.append(e.elapsed_time(f))
  print('TIME',T,name,statistics.median(ts),flush=True)
 del x,w1,w2,s1,s2,args;torch.cuda.empty_cache()

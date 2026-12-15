import torch, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
old=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'runs/c18_cublas_grouped/build'),True)
new=_import_module_from_library('glm52_c40_decode_vector',str(p/'runs/c40_decode_vector/build'),True)
T=1;torch.manual_seed(7)
x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
for adversarial in [False,True]:
 if adversarial:ids=torch.full((1,8),255,device='cuda',dtype=torch.long)
 else:ids=torch.tensor([[3,255,17,42,99,111,0,177]],device='cuda',dtype=torch.long)
 weights=torch.softmax(torch.randn(1,8,device='cuda'),-1).bfloat16()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
 args=(x,ordered.int(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
 expected=old.forward_blas(*args)
 actual=new.decode(x,ids,weights,w1,w2,s1,s2)
 d=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
 print('NUMERIC',adversarial,d.max().item(),(d>tol).sum().item(),flush=True)
 assert (d<=tol).all()
 for _ in range(10):new.decode(x,ids,weights,w1,w2,s1,s2)
 for name,call in [('C18',lambda:old.forward_blas(*args)),('C40',lambda:new.decode(x,ids,weights,w1,w2,s1,s2))]:
  v=[]
  for _ in range(15):
   z=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);z.zero_();torch.cuda.synchronize()
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();call();b.record();b.synchronize();v.append(a.elapsed_time(b))
  print('RESULT',adversarial,name,statistics.median(v),v,flush=True)

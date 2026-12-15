import torch, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
assert __import__('os').environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
a=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'runs/c18_cublas_grouped/build'),True)
b=_import_module_from_library('glm52_c40_hybrid',str(p/'runs/c40_decode_vector/hybrid-build'),True)
torch.manual_seed(20261213)
x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
for modded in [False,True]:
 ids=torch.full((1,8),255,device='cuda',dtype=torch.int64) if modded else torch.tensor([[1,3,5,7,9,44,123,255]],device='cuda')
 wt=torch.softmax(torch.rand(1,8,device='cuda'),dim=-1).bfloat16()
 q=b.decode(x,ids,wt.reshape(-1),w1,w2,s1,s2)
 xx=x.float();expected=torch.nn.functional.silu(xx@s1[0,:2048].float().T)*(xx@s1[0,2048:].float().T);expected=expected@s2[0].float().T
 for k,e in enumerate(ids[0].tolist()):
  y=(torch.nn.functional.silu(xx@w1[e,:2048].float().T)*(xx@w1[e,2048:].float().T))@w2[e].float().T
  expected=expected+y*wt[0,k].float()
 d=(q.float()-expected).abs();tol=.08+.08*expected.abs()
 print('ORACLE',modded,float(d.max()),float(d.mean()),int((d>tol).sum()),flush=True)
 assert (d<=tol).all()
 ts=[]
 for _ in range(10):b.decode(x,ids,wt.reshape(-1),w1,w2,s1,s2)
 for _ in range(15):
  flush=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);flush.zero_();torch.cuda.synchronize()
  s=torch.cuda.Event(True);e=torch.cuda.Event(True);s.record();b.decode(x,ids,wt.reshape(-1),w1,w2,s1,s2);e.record();e.synchronize();ts.append(s.elapsed_time(e))
 print('HYBRID',modded,statistics.median(ts),flush=True)

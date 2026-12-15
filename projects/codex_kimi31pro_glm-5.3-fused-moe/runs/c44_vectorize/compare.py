import torch, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
a=_import_module_from_library('glm52_c40_official',str(p/'runs/c40_decode_vector/pristine'),True)
b=_import_module_from_library('glm52_c44_unroll',str(p/'runs/c44_vectorize/unroll_build'),True)
torch.manual_seed(20261214)
x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02;s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
for duplicated in [False, True]:
 ids=(torch.full((1,8),255,dtype=torch.int64,device='cuda') if duplicated else torch.tensor([[3,255,17,42,99,111,0,177]],device='cuda',dtype=torch.int64))
 weight=torch.softmax(torch.randn(8,device='cuda'),-1).bfloat16()
 expected=a.decode(x,ids,weight,w1,w2,s1,s2);actual=b.decode(x,ids,weight,w1,w2,s1,s2)
 delta=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
 print('NUMERIC',duplicated,float(delta.max()),float(delta.mean()),int((delta>tol).sum()),flush=True)
 assert (delta<=tol).all()
 for name,fun in [('C40',lambda:a.decode(x,ids,weight,w1,w2,s1,s2)),('C44',lambda:b.decode(x,ids,weight,w1,w2,s1,s2))]:
  for _ in range(10):fun()
  ts=[]
  for _ in range(15):
   e=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);e.zero_();torch.cuda.synchronize()
   aev=torch.cuda.Event(True);bev=torch.cuda.Event(True);aev.record();fun();bev.record();bev.synchronize();ts.append(aev.elapsed_time(bev))
  print('RESULT',duplicated,name,statistics.median(ts),ts,flush=True)

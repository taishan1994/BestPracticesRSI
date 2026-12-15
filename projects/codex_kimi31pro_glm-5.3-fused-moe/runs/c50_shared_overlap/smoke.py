import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c40_official',str(p/'c40_decode_vector/pristine'),True)
b=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b.shared_toggle(0)
T=512;torch.manual_seed(20261214+T)
x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
weight=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16()
order=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
args=(x,order.int().contiguous(),counts,weight.reshape(-1).contiguous(),w1,w2,s1,s2)
ref=a.forward_blas(*args)
actual=b.forward(*args);print('BASE',torch.equal(ref,actual),flush=True);assert torch.equal(ref,actual)
b.shared_toggle(1)
for i in range(2):
 torch.cuda.synchronize();actual=b.forward(*args);torch.cuda.synchronize()
 delta=(ref.float()-actual.float()).abs();bad=(delta>.08+.08*ref.float().abs()).sum()
 print('OVERLAP',i,os.getenv("MODE","side"),'bitwise',torch.equal(ref,actual),'max',delta.max().item(),'mean',delta.mean().item(),'tolbad',int(bad),flush=True)
 b.shared_toggle(0);actual=b.forward(*args);print('OFF_AFTER',torch.equal(ref,actual),flush=True);assert torch.equal(ref,actual)
 b.shared_toggle(1)

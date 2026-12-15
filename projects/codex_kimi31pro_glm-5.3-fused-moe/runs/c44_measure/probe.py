from pathlib import Path
import os, torch
from torch.utils.cpp_extension import _import_module_from_library
P=Path(__file__).resolve().parents[2]
mask='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
assert os.environ['CUDA_VISIBLE_DEVICES']==mask, os.environ['CUDA_VISIBLE_DEVICES']
lib=_import_module_from_library('glm52_c40_official',str(P/'runs/c40_decode_vector/pristine'),True)
torch.manual_seed(20261213);torch.cuda.set_device(0)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
torch.cuda.cudart().cudaProfilerStart()
for T in [512,2048,4096,8192]:
 torch.manual_seed(T+41);x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 logits=torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda');vals,ids=torch.topk(logits,8,dim=-1)
 wt=torch.softmax(vals,dim=-1).bfloat16();order=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
 lib.forward_blas(x,order.int().contiguous(),counts,wt.reshape(-1).contiguous(),w1,w2,s1,s2)
 torch.cuda.synchronize()
 del x,logits,vals,ids,wt,order,counts
 # profiling snapshots are free of timed evaluator counters.
T=1;x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
ids=torch.tensor([[3,255,17,42,99,111,0,177]],device='cuda',dtype=torch.int64);wt=torch.softmax(torch.randn(8,device='cuda'),dim=-1).bfloat16()
torch.cuda.cudart().cudaProfilerStart()
lib.decode(x,ids,wt,w1,w2,s1,s2);torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()

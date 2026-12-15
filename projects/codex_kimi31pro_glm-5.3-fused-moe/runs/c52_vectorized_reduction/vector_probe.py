import os,statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c.gpu.to_save_match_card_CORRECT_ROLE' if False else os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parent
m=_import_module_from_library('glm52_c52_reduction_probe',str(p/'fn_probe'),True)
for T in [512,8192]:
 torch.manual_seed(T+5)
 rows=T*8
 down=torch.randn(rows,4096,dtype=torch.bfloat16,device='cuda')
 ids=torch.randint(0,256,(rows,),device='cuda',dtype=torch.int64)
 order=torch.argsort(ids)
 weights=torch.softmax(torch.randn(rows,device='cuda'),-1).bfloat16()
 y=m.reduce_only(down,order.int().contiguous(),weights,T)
 delindex=order//8
 expected=down[order].float()*weights[:,None]
 actual=torch.zeros_like(y)
 actual.index_add_(0,delindex,expected)
 d=(y-actual).abs()
 assert (d<=.08+.08*actual.abs()).all(),(float(d.max()),int((d>.08+.08*actual.abs()).sum()))
 print('NUMERIC',T,float(d.max()),'bad',int((d>.08+.08*actual.abs()).sum()),flush=True)
 flush=torch.empty(32*1024*1024,device='cuda',dtype=torch.float32);times=[]
 for _ in range(10):m.reduce_only(down,order.int().contiguous(),weights,T)
 for _ in range(15):
  flush.zero_();torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
  a.record();m.reduce_only(down,order.int().contiguous(),weights,T);b.record();b.synchronize();times.append(a.elapsed_time(b))
 print('REDUCE_SCALAR_MS',T,statistics.median(times),'rows',rows,flush=True)

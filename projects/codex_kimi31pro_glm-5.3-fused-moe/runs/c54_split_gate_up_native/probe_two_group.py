"""Compare two real W1 group batches under forced per-child synchronization."""
import os
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
assert os.environ.get('DEBUG_SYNC_GROUPED')=='1'
b=_import_module_from_library('glm52_c54_split_gate_up','build',True)
for n0,n1,row in [(4,3,4),(4,4,2048),(16,17,16)]:
 torch.manual_seed(919);x=torch.randn(n0+n1,4096,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(2,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 ref=b.probe_w1(x,w,n0,n1,False)
 for i in range(3):
  got=b.probe_w1(x,w,n0,n1,True)
  for c0,c1 in [(0,n0),(n0,n0+n1)]:
   for j0,j1 in [(0,row),(2048,2048+row)]:
    diff=(ref[c0:c1,j0:j1].float()-got[c0:c1,j0:j1].float()).abs()
    print('PAIR',n0,n1,i,'g',c0,'j',j0,'max',float(diff.max()),'badcount',int((diff>0).sum()),'finite',bool(got.float().isfinite().all()),flush=True)
  print('PAIR complete',n0,n1,i,'bitwise',torch.equal(ref,got),flush=True)

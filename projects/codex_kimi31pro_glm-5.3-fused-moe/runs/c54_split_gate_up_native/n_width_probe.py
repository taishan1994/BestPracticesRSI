import os
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
b=_import_module_from_library('glm52_c54_split_gate_up','build',True)
torch.manual_seed(42)
for n in [4096,2048,1024,64]:
 with torch.profiler.record_function(f'S Single N{n}'):
  for i in range(2):
   x=torch.randn(512,4096,device='cuda',dtype=torch.bfloat16)
   w=torch.randn(n,4096,device='cuda',dtype=torch.bfloat16)*.02
   y=b.gemm_blas(x,w)
   torch.cuda.synchronize()
   print('S',n,'SUM',float(y.float().sum()),flush=True)
with torch.profiler.record_function('B pair full 4096'):
 x=torch.randn(8,4096,device='cuda',dtype=torch.bfloat16);w=torch.randn(2,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 y=b.probe_w1(x,w,4,4,False);torch.cuda.synchronize();print('B SUM',float(y.float().sum()),flush=True)
with torch.profiler.record_function('C pair split 2048'):
 x=torch.randn(8,4096,device='cuda',dtype=torch.bfloat16);w=torch.randn(2,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 y=b.probe_w1(x,w,4,4,True);torch.cuda.synchronize();print('C SUM',float(y.float().sum()),flush=True)

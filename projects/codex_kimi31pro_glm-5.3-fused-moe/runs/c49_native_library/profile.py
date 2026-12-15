import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parent
m=_import_module_from_library('glm52_c49_native_blas',str(p/'build'),True)
torch.cuda.cudart().cudaProfilerStart()
for M,N,K in [(16,4096,4096),(386,4096,4096),(8192,4096,4096)]:
 torch.manual_seed(M)
 x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)*.02
 y=m.gemm_blas(x,w)
 torch.cuda.synchronize()
 print(M,'ok',y.abs().max().item(),flush=True)
torch.cuda.cudart().cudaProfilerStop()

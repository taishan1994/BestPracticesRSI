from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parent/'new_builder'
m=_import_module_from_library('glm52_c44_new_builder',str(p),True)
print('BEGIN',flush=True)
x=torch.randn(2,2048,device='cuda',dtype=torch.bfloat16)
w=torch.randn(4096,2048,device='cuda',dtype=torch.bfloat16)*.02
print('CALL',flush=True)
y=m.gemm_blas(x,w)
print('AFTER',float(y.float().abs().max()),flush=True)

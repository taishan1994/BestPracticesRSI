from torch.utils.cpp_extension import _import_module_from_library
import torch
m=_import_module_from_library('glm52_c47_k_outer','runs/c47_k_outer_packed/build',True)
N,K=129,64
torch.manual_seed(391)
x=torch.randn(1,K,device='cuda',dtype=torch.bfloat16);w=(torch.randn(N,K,device='cuda',dtype=torch.bfloat16)*.02).bfloat16()
a=m.k_outer_matrix(x,w).float();print('output128',a[0,128].item());b=m.gemm_blas(x,w).float();print('reference128',b[0,128].item())

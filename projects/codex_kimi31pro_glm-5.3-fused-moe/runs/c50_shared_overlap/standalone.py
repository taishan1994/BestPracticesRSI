import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c40_official',str(p/'c40_decode_vector/pristine'),True)
b=_import_module_from_library('glm52_c50_single_native',str(p/'c50_shared_overlap/standalone-build'),True)
x=torch.randn(512,4096,device='cuda',dtype=torch.bfloat16)
w=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
ref=a.gemm_blas_strided(x,w.squeeze(0))
act=b.c50_single(x,w)
torch.cuda.synchronize()
d=(ref.float()-act.float()).abs()
print('rank_corrected_native_single',d.max().item(),d.mean().item(),torch.isfinite(act).all().item(),act.dtype,act.shape,flush=True)
print('control_params',b.blas_params(x,w),flush=True)

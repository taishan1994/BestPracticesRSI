"""W1 only: real grouped API, independent input and weight buffers."""
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parents[1]
a=_import_module_from_library('glm52_c50_shared_overlap',str(p/'c50_shared_overlap/build'),True)
b=_import_module_from_library('glm52_c54_split_gate_up',str(p/'c54_split_gate_up_native/build'),True)
for rows in (1,3,16,32):
    for width in (4096,2048):
        x=torch.randn(rows,4096,device='cuda',dtype=torch.bfloat16)
        w=torch.randn(width,4096,device='cuda',dtype=torch.bfloat16)*.02
        for name,af,bf in [('grouped',a.gemm_blas,b.gemm_blas),('single',a.gemm_blas_strided,b.gemm_blas_strided)]:
            ref=af(x,w)
            got=bf(x,w)
            delta=(ref.float()-got.float()).abs()
            print('W1',rows,width,name,'max',float(delta.max()),'bitwise',torch.equal(ref,got),flush=True)
            assert torch.equal(ref,got)
print('W1 microprobe PASS',flush=True)

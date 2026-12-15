import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).parent
ours=_import_module_from_library('glm52_c57_transpose_kernel',str(p/'build_transpose'),True)
ref=_import_module_from_library('glm52_c50_shared_overlap',str(p.parent/'c50_shared_overlap/build'),True)
torch.manual_seed(662)
for rows in [(16,16),(16,25),(4,4),(56,17),(256,256),(512,386)]:
 k=4096;n=4096
 x=torch.randn(sum(rows),k,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(len(rows),n,k,device='cuda',dtype=torch.bfloat16)*.02
 ct=ours.transposed(x,w,rows)
 y=ct.t().contiguous()
 offsets=[0]+list(torch.cumsum(torch.tensor(rows[:-1]),0).tolist())
 expected=torch.cat([ref.gemm_blas(x[s:s+r],w[i]) for i,(s,r) in enumerate(zip offsets([0]+list(torch.cumsum(torch.tensor(rows[:-1]),0).tolist()),rows))])
 d=(expected.float()-y.float()).abs();bad=int((d>.08+.08*expected.float().abs()).sum())
 print('NSWAP',rows,'max',float(d.max()),'bad',bad,'finite',bool(y.float().isfinite().all()),flush=True)
 assert not bad

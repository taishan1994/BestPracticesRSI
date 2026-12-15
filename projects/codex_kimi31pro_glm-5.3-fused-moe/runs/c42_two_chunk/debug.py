from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parents[2]
a=_import_module_from_library('glm52_c18_cublas_grouped',str(p/'runs/c18_cublas_grouped/build'),True)
b=_import_module_from_library('glm52_c42_two_chunk',str(p/'runs/c42_two_chunk/build'),True)
for rows in [1,16,31]:
 for size in [(2048,512),(4096,2048),(8192,4096)]:
  torch.manual_seed(8+rows);x=torch.randn(rows,size[1],device='cuda',dtype=torch.bfloat16);w=torch.randn(size[0],size[1],device='cuda',dtype=torch.bfloat16)*.02
  y0=a.gemm_blas_strided(x,w);y1=b.probe(x,w);d=(y0.float()-y1.float()).abs()
  print('PROBE',rows,size,float(d.max()),float(y0.float().abs().mean()),float(y1.float().abs().mean()),flush=True)

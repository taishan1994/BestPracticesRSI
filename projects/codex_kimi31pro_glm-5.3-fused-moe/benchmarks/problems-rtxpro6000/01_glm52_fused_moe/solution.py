"""GLM-5.3 Fused MoE CUDA/CUTLASS candidate.

Every shared and routed expert is executed. Row-major tokens and column-major
weight interpretation use a validated BF16 CUTLASS grouped GEMM; no Triton.
"""
from pathlib import Path
import torch
from torch import nn
from torch.utils.cpp_extension import load

class Model(nn.Module):
 def __init__(self,T,E,top_k,n_shared,H,I):
  super().__init__()
  if (E,top_k,n_shared,H,I)!=(256,8,1,4096,2048):
   raise ValueError("Expected official GLM fused MoE geometry")
  self.T,self.E,self.top_k,self.n_shared,self.H,self.I=T,E,top_k,n_shared,H,I
  self.w1_routed=nn.Parameter(torch.empty(E,2*I,H,dtype=torch.bfloat16))
  self.w2_routed=nn.Parameter(torch.empty(E,H,I,dtype=torch.bfloat16))
  self.w1_shared=nn.Parameter(torch.empty(n_shared,2*I,H,dtype=torch.bfloat16))
  self.w2_shared=nn.Parameter(torch.empty(n_shared,H,I,dtype=torch.bfloat16))
  self._ext=None
  self._build_dir=Path.home()/'.cache'/'glm52_rsi'/'c61_adaptive_n256_official'
  self._build_dir.mkdir(exist_ok=True,parents=True)
 def _load_native(self):
  if self._ext is None:
   here=Path(__file__).resolve()
   self._ext=load(name='glm52_c61_adaptive_n256',
    sources=[str(here.with_name('glm52_cublas_grouped.cu'))],
    build_directory=str(self._build_dir),
    extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],
    extra_cflags=['-O3','-std=c++17'],
   extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED',
      '-gencode','arch=compute_120,code=sm_120'],
    extra_ldflags=['-lcublas'],verbose=True)
  self._ext.shared_toggle(1)
  self._ext.c61_set_n_width(256)
  self._ext.c61_set_slice_rows(192)
  return self._ext
 def forward(self,x,ids,weights):
  self._load_native()
  if x.size(0)==1:
   return self._ext.decode(x,ids,weights.reshape(-1).contiguous(),self.w1_routed,self.w2_routed,self.w1_shared,self.w2_shared)
  ordered=torch.argsort(ids.reshape(-1),stable=True)
  counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=self.E).int().cpu()
  return self._ext.forward(x,ordered.to(torch.int32).contiguous(),counts,
    weights.reshape(-1).contiguous(),self.w1_routed,self.w2_routed,
    self.w1_shared,self.w2_shared)

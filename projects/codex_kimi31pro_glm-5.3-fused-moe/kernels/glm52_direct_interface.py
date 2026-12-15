"""Complete BF16 MoE control using a single GEMM per nonempty expert."""
import torch
from pathlib import Path
from torch import nn
from torch.utils.cpp_extension import load
class Model(nn.Module):
 def __init__(self,T,E,top_k,n_shared,H,I):
  super().__init__();self.T,self.E,self.top_k,self.n_shared,self.H,self.I=T,E,top_k,n_shared,H,I
  if (E,top_k,n_shared,H,I)!=(256,8,1,4096,2048):raise ValueError('Geometry unsupported')
  self.w1_routed=nn.Parameter(torch.empty(E,2*I,H,dtype=torch.bfloat16))
  self.w2_routed=nn.Parameter(torch.empty(E,H,I,dtype=torch.bfloat16))
  self.w1_shared=nn.Parameter(torch.empty(n_shared,2*I,H,dtype=torch.bfloat16))
  self.w2_shared=nn.Parameter(torch.empty(n_shared,H,I,dtype=torch.bfloat16))
  self._ext=None
 def forward(self,x,expert_ids,expert_weights):
  assert x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
  assert expert_ids.contiguous() is not None
  if self._ext is None:
   build=Path.home()/'.cache/glm52_rsi/direct_v1';build.mkdir(exist_ok=True,parents=True)
   self._ext=load('glm52_direct_v1',[str(Path(__file__).with_name('glm52_fused_moe_direct.cu'))],build_directory=str(build),extra_cuda_cflags=['-O3'],extra_ldflags=['-lcublas'],verbose=True)
  packed=torch.argsort(expert_ids.reshape(-1),stable=True)
  sorted_ids=expert_ids.reshape(-1).index_select(0,packed)
  counts=torch.bincount(sorted_ids,minlength=self.E).cumsum(0).cpu()
  return self._ext.fused(x,packed.to(torch.int32),expert_weights.contiguous(),counts,packed.to(torch.int32),self.w1_routed,self.w2_routed,self.w1_shared,self.w2_shared)

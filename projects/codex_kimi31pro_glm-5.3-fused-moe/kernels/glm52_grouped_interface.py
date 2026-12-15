"""Native grouped BF16 MoE. All eight routed experts per token are executed."""
from pathlib import Path
import torch
from torch import nn
from torch.utils.cpp_extension import load

class Model(nn.Module):
 def __init__(self,T,E,top_k,n_shared,H,I):
  super().__init__();self.T,self.E,self.top_k,self.n_shared,self.H,self.I=T,E,top_k,n_shared,H,I
  if (E,top_k,n_shared,H,I)!=(256,8,1,4096,2048):raise ValueError('Expected GLM fused MoE geometry')
  self.w1_routed=nn.Parameter(torch.empty(E,2*I,H,dtype=torch.bfloat16));self.w2_routed=nn.Parameter(torch.empty(E,H,I,dtype=torch.bfloat16))
  self.w1_shared=nn.Parameter(torch.empty(n_shared,2*I,H,dtype=torch.bfloat16));self.w2_shared=nn.Parameter(torch.empty(n_shared,H,I,dtype=torch.bfloat16))
  self._ext=None
 def forward(self,x,ids,weights):
  if self._ext is None:
   build=Path.home()/'.cache/glm52_rsi/grouped_v1';build.mkdir(exist_ok=True,parents=True)
   self._ext=load(name='glm52_grouped_v1',sources=[str(Path(__file__).with_name('glm52_fused_moe_grouped.cu'))],build_directory=str(build),extra_cuda_cflags=['-O3'],extra_ldflags=['-lcublas'],verbose=True)
  if self._ext is None:raise RuntimeError('native loader failed')
  down,routes,offsets=self._ext.routed(x,ids,self.w1_routed,self.w2_routed)
  gu=x@self.w1_shared[0].T;h=self._ext.activate(gu);shared=h@self.w2_shared[0].T
  return self._ext.reduce_output(shared,down,routes,weights.reshape(-1))

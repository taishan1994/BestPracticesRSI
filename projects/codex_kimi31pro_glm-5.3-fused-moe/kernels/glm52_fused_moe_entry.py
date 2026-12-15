"""Correct CUDA-backed GLM-5.3 fused MoE control. No upstream traces.

A GEMM is executed for every nonempty routed expert and all rows in every
expert, while routing, SiLU gate-up, FP32 weighted accumulation and BF16 output
are custom CUDA kernels. ``counts`` is transferred once per call, rather than
syncing for every bucket. The entrypoint keeps the exact reference parameters.
"""
from pathlib import Path
import torch
from torch import nn
from torch.utils.cpp_extension import load
from pathlib import Path
class Model(nn.Module):
 def __init__(self,T,E,top_k,n_shared,H,I):
  super().__init__()
  if (E,top_k,n_shared,H,I)!=(256,8,1,4096,2048):
   raise ValueError('Expected official GLM fused MoE geometry')
  self.T,self.E,self.top_k,self.n_shared,self.H,self.I=T,E,top_k,n_shared,H,I
  self.w1_routed=nn.Parameter(torch.empty(E,2*I,H,dtype=torch.bfloat16))
  self.w2_routed=nn.Parameter(torch.empty(E,H,I,dtype=torch.bfloat16))
  self.w1_shared=nn.Parameter(torch.empty(n_shared,2*I,H,dtype=torch.bfloat16))
  self.w2_shared=nn.Parameter(torch.empty(n_shared,H,I,dtype=torch.bfloat16))
  self._ext=None
  self._build_dir=Path.home()/".cache"/"glm52_rsi"/"control_c06"
  self._build_dir.mkdir(exist_ok=True,parents=True)
 def _load_native(self):
  if self._ext is None:
   self._ext=load(name='glm52_control_c06',sources=[str(Path(__file__).with_name('glm52_fused_moe_solution_v2.cu'))],
    build_directory=str(self._build_dir),extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_cflags=['-O3','-std=c++17'],verbose=True)
   return
 def forward(self,x,ids,weights):
  self._load_native()
  ext=self._ext
  ids=ids.contiguous();weights=weights.contiguous()
  routes=torch.argsort(ids.reshape(-1),stable=True)
  sorted_ids=ids.reshape(-1).index_select(0,routes)
  counts=torch.bincount(sorted_ids,minlength=self.E).cpu()
  packed=ext.gather(x,routes.to(torch.int32).contiguous())
  shared_h=ext.activate(x@self.w1_shared[0].transpose(0,1))
  shared_y=shared_h@self.w2_shared[0].transpose(0,1)
  acc=ext.init_shared(shared_y)
  offset=0
  for expert in range(self.E):
   count=int(counts[expert])
   if not count:continue
   x_e=packed[offset:offset+count]
   h=ext.activate(x_e@self.w1_routed[expert].transpose(0,1))
   y=h@self.w2_routed[expert].transpose(0,1)
   acc=ext.routed_reduce(y,routes[offset:offset+count].to(torch.int32),weights.reshape(-1),acc)
   offset+=count
  return ext.to_bf16(acc)

from pathlib import Path
import torch
from torch.utils.cpp_extension import load
p=Path(__file__).parent
b=p/'unit-build';b.mkdir(exist_ok=True)
n=load(name='glm52_c39_unit',sources=[str(p/'unit.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'],verbose=False)
for rows in [1,16]:
 for K in [16,32,64,128]:
  torch.manual_seed(K)
  x=torch.zeros(1,rows,K,device='cuda',dtype=torch.bfloat16);w=torch.zeros(1,16,K,device='cuda',dtype=torch.bfloat16)
  for k in range(K): x[0,:,k]=k+1
  for j in range(16): w[0,j,:]=j+1
  y=n.group(x,w,rows).float()
  e=x.float()@w.float().transpose(1,2)
  print('CASE',rows,K,'max',float((y-e).abs().max()),'expect',e[0,0,:].tolist(),flush=True)
  print('actual0',y[0,0,:].tolist(),flush=True)

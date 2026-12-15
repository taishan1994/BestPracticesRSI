from pathlib import Path
import torch,statistics
from torch.utils.cpp_extension import load
p=Path(__file__).parent;b=p/'load-only-build';b.mkdir(exist_ok=True)
n=load(name='glm52_c39_load_only',sources=[str(p/'load_only.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'],verbose=True)
for G,rows,N,K in [(3,1,128,128),(3,1,8192,128),(8,16,4096,4096)]:
 torch.manual_seed(K)
 x=torch.randn(G,rows,K,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 y=n.group(x,w,rows).float();e=x.float()@w.float().transpose(1,2)
 d=(y-e).abs();print('CASE',G,rows,N,K,'max',d.max().item(),'mean',d.mean().item(),flush=True)
 assert torch.allclose(y,e,atol=.02,rtol=.02)

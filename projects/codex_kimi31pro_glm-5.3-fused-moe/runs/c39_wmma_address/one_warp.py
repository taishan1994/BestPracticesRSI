from pathlib import Path
import torch,statistics
from torch.utils.cpp_extension import load
p=Path(__file__).parent;b=p/'one-warp-build';b.mkdir(exist_ok=True)
n=load(name='glm52_c39_one_warp',sources=[str(p/'one_warp.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'],verbose=True)
for G,rows,N,K in [(3,1,128,128),(3,1,8192,128),(8,16,4096,4096),(256,16,4096,2048)]:
 torch.manual_seed(K)
 x=torch.randn(G,rows,K,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 y=n.group(x,w,rows).float();e=x.float()@w.float().transpose(1,2)
 d=(y-e).abs();print('CASE',G,rows,N,K,'max',d.max().item(),'mean',d.mean().item(),flush=True)
 assert torch.allclose(y,e,atol=.02,rtol=.02)
 for _ in range(5):n.group(x,w,rows)
 times=[]
 for i in range(15):
  z=torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
  s=torch.cuda.Event(True);t=torch.cuda.Event(True);s.record();n.group(x,w,rows);t.record();t.synchronize();times.append(s.elapsed_time(t))
 print('TIME',G,rows,N,K,statistics.median(times),flush=True)

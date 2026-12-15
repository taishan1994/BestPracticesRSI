from pathlib import Path
import torch, statistics
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/'build';b.mkdir(exist_ok=True)
n=load(name='glm52_c43_async_wmma',sources=[str(p/'probe.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'],verbose=True)
for G,M,N,K in [(8,1,4096,4096),(256,16,4096,2048),(256,16,4096,4096)]:
 torch.manual_seed(K);x=torch.randn(G,M,K,device='cuda',dtype=torch.bfloat16);w=torch.randn(G,N,K,device='cuda',dtype=torch.bfloat16)*.02
 y=n.group(x,w,M).float();e=x.float()@w.true().transpose(1,2) if False else x.float()@w.float().transpose(1,2)
 d=(y-e).abs();print('CASE',G,M,N,K,'max',d.max().item(),'mean',d.mean().item(),flush=True)
 assert torch.allclose(y,e,atol=.02,rtol=.02)
 for _ in range(10):n.group(x,w,M)
 ts=[]
 for _ in range(15):
  flush=torch.empty(128*1024*1024//4,device='cuda',dtype=torch.float32);flush.zero_();torch.cuda.synchronize()
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();n.group(x,w,M);b.record();b.synchronize();ts.append(a.elapsed_time(b))
 print('TIME',G,M,N,K,statistics.median(ts),'GBPS_WEIGHT',G*N*K*2/statistics.median(ts)/1e6,flush=True)

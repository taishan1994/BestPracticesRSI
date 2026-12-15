import torch
from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parents[2]
build=Path.home()/'.cache/glm52_rsi/cutlass_proof';build.mkdir(parents=True,exist_ok=True)
ext=load('glm52_cutlass_nt_proof',sources=[str(p/'runs/c07_grouped_lt/cutlass_proof.cu')],build_directory=str(build),extra_include_paths=[str(p.parent.parent/'third_party/cutlass-4.3.5/include')],extra_cuda_cflags=['-O3','-gencode','arch=compute_120,code=sm_120','--expt-relaxed-constexpr'],extra_cflags=['-O2','-std=c++17'],extra_ldflags=['-lcudart'],verbose=True)
a,pd=ext if False else (None,None)
for nn,mm,k in [(1,4096,4096),(128,4096,2048),(33,320,512)]:
 x=(torch.randn(nn,k,device='cuda')*.02).bfloat16();w=(torch.randn(mm,k,device='cuda')*.02).bfloat16()
 y=ext.row_major_gemm(x,w);torch.cuda.synchronize()
 ref=x.float()@w.float().T;d=(y.float()-ref).abs()
 print('N/M/K',nn,mm,k,'maxdiff',d.max().item(),'mean',ref.abs().mean().item(),'actualmean',y.abs().float().mean().item(),flush=True)
 assert torch.isfinite(y).all()
 assert torch.allclose(y.float(),ref,atol=.08,rtol=.08),(nn,mm,k,d.max().item())

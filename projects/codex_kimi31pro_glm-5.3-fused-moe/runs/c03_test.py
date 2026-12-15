import torch
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[1]
source=root/'runs/c03_cutlass.cu';build=root/'runs/c03_build'
ext=load('glm52_cutlass_c03',sources=[str(source)],build_directory=str(build),extra_include_paths=[str(root.parent.parent/'third_party/cutlass-4.3.5/include')],extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr'],extra_ldflags=['-lcudart'],verbose=True)
x=(torch.randn(16,256,device='cuda')*.02).bfloat16();w=(torch.randn(1,128,256,device='cuda')*.02).bfloat16()
for row in [True,False]:
 y=ext.grouped(x,w,row);ref=x@w[0].T
 print('row',row,'maxabsdiff',(y.float()-ref.float()).abs().max().item(),'mean',ref.float().abs().mean().item(),'actual',y.float().abs().mean().item(),flush=True)
 assert torch.allclose(y.float(),ref.float(),atol=.08,rtol=.08)
print('CUTLASS_GROUOP_PROBE_PASS',flush=True)

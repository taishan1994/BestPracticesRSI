import torch
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[2]
source=root/'runs/c02/api_probe/group_probe.cu'
print('BUILD_SOURCE=',source,flush=True)
ext=load('glm52_group_api_probe5',sources=[str(source)],build_directory=str(source.parent),verbose=True,extra_ldflags=['-lcublas'],with_cuda=True)
x=torch.randn(2,1,8,device='cuda',dtype=torch.bfloat16)
w=torch.randn(2,6,8,device='cuda',dtype=torch.bfloat16)
y,ref=ext.grouped_probe(x,w)
print('actual',y,flush=True); print('expected',ref,flush=True)
print('MAX_ABS_DIFF=',(y-ref).abs().max().item(),flush=True)
assert torch.allclose(y,ref,atol=.03,rtol=.03)
print('GROUPED_PROBE_PASS',flush=True)

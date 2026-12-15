from pathlib import Path
import torch
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parent
ext=load('glm52_device_probe',sources=[str(root/'probe.cu')],build_directory=str(root),extra_ldflags=['-lcublas'],verbose=True)
x=torch.randn(4,1,8,dtype=torch.bfloat16,device='cuda')
w=torch.randn(4,6,8,dtype=torch.bfloat16,device='cuda')
y=torch.empty(4,1,6,dtype=torch.bfloat16,device='cuda')
print('result=',ext.probe(x,w,y,False),flush=True)
print('expected=',x@w.transpose(1,2),flush=True)
print('DEV_PTR_ARRAY_PROBE_HOST_SUCCESS',flush=True)

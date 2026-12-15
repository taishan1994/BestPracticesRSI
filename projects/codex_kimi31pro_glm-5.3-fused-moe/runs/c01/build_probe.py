from pathlib import Path
from torch.utils.cpp_extension import load
import torch
p=Path(__file__).with_name("api_probe.cpp")
ext=load("glm52_api_probe",sources=[str(p)],with_cuda=True,extra_cflags=["-O3"],verbose=True)
a=torch.randn((512,4096),device="cuda",dtype=torch.bfloat16)
b=torch.randn((2048,4096),device="cuda",dtype=torch.bfloat16)
ext.probe(a,b)
print("op parameters validated")

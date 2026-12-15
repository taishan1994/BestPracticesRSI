from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
p=Path(__file__).resolve().parent;m=_import_module_from_library("glm52_both_kernels",str(p/"both_build"),True)
torch.manual_seed(67);x=torch.randn(1,16,128,device="cuda",dtype=torch.bfloat16)
w=torch.randn(1,128,128,device="cuda",dtype=torch.bfloat16)*.02
expected=x.float()@w.float().transpose(1,2)
for which in [0,1]:
 y=m.run(x,w,which).float();d=(y-expected).abs();print("WHICH",which,"max",float(d.max()),"mean",float(d.mean()),"expected",expected[0,0,:8].tolist(),"actual",y[0,0,:8].tolist(),flush=True)

import os,sys,time
from pathlib import Path
import torch
here=Path.cwd();sys.path.insert(0,str(here/'kernels'));sys.path.insert(0,str(here/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'))
print('CUDA',os.environ.get('CUDA_VISIBLE_DEVICES'),torch.cuda.device_count(),flush=True)
start=time.time()
from torch.utils.cpp_extension import _import_module_from_library
path=Path.home()/'.cache/glm52_rsi/control_v1'
ext=_import_module_from_library('glm52_control_v2',str(path),True)
print('LIBRARY_READY',time.time()-start,flush=True)
import glm52_fuse_interface
print('CLASS_IMPORT',glm52_fuse_interface.__file__,glm52_fuse_interface.Model,flush=True)
candidate=glm52_fuse_interface.Model(1,256,8,1,4096,2048).to('cuda');candidate._ext=ext
print('MODEL_READY',time.time()-start,flush=True)
x=torch.randn((1,4096),device='cuda',dtype=torch.bfloat16)
ids=torch.tensor([[1,9,18,20,100,121,222,250]],dtype=torch.int64,device='cuda')
weights=torch.rand((1,8),device='cuda',dtype=torch.bfloat16)
print('SORT_BEGIN',time.time()-start,flush=True)
p=torch.argsort(ids.reshape(-1),stable=True)
print('SORT_DONE',time.time()-start,p,flush=True)
expert_id_per_row=ids.reshape(-1).index_select(0,p)
counts=torch.bincount(expert_id_per_row,minlength=candidate.E)
print('COUNT_DONE',time.time()-start,counts.sum().item(),flush=True)
routes=p.to(torch.int32).contiguous()
print('GATHER_CALL',time.time()-start,flush=True)
packed=ext.gather(x,routes)
print('GATHER_FINISH',time.time()-start,(packed-x[0]).abs().max().item(),flush=True)
with torch.no_grad():candidate.w1_shared.normal_(0,.02)
print('SHARED_GEMM',time.time()-start,flush=True)
gu=x@candidate.w1_shared[0].transpose(0,1)
print('SHARED_ACTIV',time.time()-start,flush=True)
h=ext.activate(gu)
print('SHARED_GEMM2',time.time()-start,flush=True)
y=h@candidate.w2_shared[0].transpose(0,1)
print('SHARED_COMP',y[0,:4],time.time()-start,flush=True)

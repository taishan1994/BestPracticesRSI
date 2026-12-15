import os,sys,time,torch
from pathlib import Path
here=Path.cwd();sys.path[:0]=[str(here/'kernels'),str(here/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe')]
from torch.utils.cpp_extension import _import_module_from_library
ext=_import_module_from_library('glm52_control_v2',str(Path.home()/'.cache/glm52_rsi/control_v1'),True)
import glm52_fuse_interface as g
start=time.time();candidate=g.Model(1,256,8,1,4096,2048).to(device='cuda');candidate._ext=ext
print('MODEL_READY',time.time()-start,flush=True)
x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
ids=torch.tensor([[1,9,18,20,100,121,222,250]],dtype=torch.int64,device='cuda')
weights=torch.rand(1,8,device='cuda',dtype=torch.bfloat16)
for name in ['w1_routed','w2_routed','w1_shared','w2_shared']:
 with torch.no_grad():getattr(candidate,name).normal_(0,.02)
print('WEIGHTS_READY',time.time()-start,flush=True)
packed_ids=torch.argsort(ids.reshape(-1),stable=True)
routes=packed_ids.to(torch.int32).contiguous()
expert_id_per_row=ids.reshape(-1).index_select(0,packed_ids)
counts=torch.bincount(expert_id_per_row,minlength=candidate.E)
packed_x=ext.gather(x,routes)
shared_acc=torch.zeros_like(x,dtype=torch.float)
for s in range(len(candidate.w1_shared)):
 gu=x@candidate.w1_shared[s].transpose(0,1)
 h=ext.activate(gu)
 shared_y=h@candidate.w2_shared[s].transpose(0,1)
 shared_acc=ext.init_shared(shared_y,shared_acc,False)
print('DONE_SHARED',shared_acc[0,:4],time.time()-start,flush=True)
expert_start=0
for e in range(candidate.E):
 count=int(counts[e].item())
 if count==0:continue
 rows=packed_x.narrow(0,expert_start,count)
 print('BEFORE_GEMM',e,time.time()-start,flush=True)
 gu=rows@candidate.w1_routed[e].transpose(0,1)
 h=ext.activate(gu)
 print('BEFORE_GEMM2',e,time.time()-start,flush=True)
 y=h@candidate.w2_routed[e].transpose(0,1)
 print('BEFORE_REDUCE',e,time.time()-start,flush=True)
 shared_acc=ext.routed_reduce(y,routes.narrow(0,expert_start,count),weights.reshape(-1),shared_acc)
 print('DONE_EXPERT',e,count,time.time()-start,flush=True)
 expert_start+=count
print('DONE_MANUAL',ext.to_bf16(shared_acc)[0,:4],time.time()-start,flush=True)

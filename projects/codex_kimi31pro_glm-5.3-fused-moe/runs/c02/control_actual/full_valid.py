import os,sys,time,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
import reference
from torch.utils.cpp_extension import _import_module_from_library
ext=_import_module_from_library('glm52_control_v2',str(ROOT/'runs/c02/control_build'),True)
import glm52_fuse_interface as module
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
model=module.Model(1,256,8,1,4096,2048).to('cuda').eval();model._ext=ext
ref=reference.Model.__new__(reference.Model);torch.nn.Module.__init__(ref)
for a,v in dict(T=1,E=256,top_k=8,n_shared=1,H=4096,I=2048).items():setattr(ref,a,v)
torch.manual_seed(42)
for name,dims in [('w1_routed',(256,4096,4096)),('w2_routed',(256,4096,2048)),('w1_shared',(1,4096,4096)),('w2_shared',(1,4096,2048))]:
 setattr(ref,name,torch.nn.Parameter((torch.randn(dims,device='cuda')*.02).bfloat16()))
model.load_state_dict(ref.state_dict(),strict=True)
x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16);ids=torch.tensor([[83,17,55,194,2,112,240,111]],dtype=torch.int64,device='cuda');weights=torch.rand(1,8,device='cuda',dtype=torch.bfloat16)
print('START_REF',flush=True)
with torch.no_grad():expected=ref(x,ids,weights)
print('START_MODEL',flush=True)
with torch.no_grad():actual=model(x,ids,weights)
delta=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
summary=dict(T=1,max_abs_diff=delta.max().item(),mean_abs_diff=delta.mean().item(),bad_count=int((delta>tol).sum()),reference_mean=expected.float().abs().mean().item(),passed=torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08))
print('VALIDATION',json.dumps(summary),flush=True)
assert summary['passed']
for i in range(5):
 a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();model(x,ids,weights);b.record();b.synchronize();print('GPU_EVENT_MS',i,a.elapsed_time(b),flush=True)

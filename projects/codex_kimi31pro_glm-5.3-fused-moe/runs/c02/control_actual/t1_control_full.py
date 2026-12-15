import os,sys,time,torch,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
import reference,glm52_fuse_interface as interface
from torch.utils.cpp_extension import _import_module_from_library
ext=_import_module_from_library('glm52_control_v2',str(ROOT/'runs/c02/control_build'),True)
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
model=interface.Model(1,256,8,1,4096,2048).to('cuda').eval();model._ext=ext
ref=reference.Model.__new__(reference.Model);torch.nn.Module.__init__(ref)
for attr,v in dict(T=1,E=256,top_k=8,n_shared=1,H=4096,I=2048).items():setattr(ref,attr,v)
torch.manual_seed(42)
for name,dims in [('w1_routed',(256,4096,4096)),('w2_routed',(256,4096,2048)),('w1_shared',(1,4096,4096)),('w2_shared',(1,4096,2048))]:
 setattr(ref,name,torch.nn.Parameter((torch.randn(dims,device='cuda')*.02).bfloat16()))
model.load_state_dict(ref.state_dict(),strict=True)
torch.manual_seed(2026);x=(torch.randn(1,4096,device='cuda')*.1).bfloat16();ids=torch.randperm(256,device='cuda')[:8].reshape(1,8);weights=torch.rand(1,8,device='cuda',dtype=torch.bfloat16)
print('COMPUTE_REFERENCE',flush=True)
with torch.no_grad():expected=ref(x,ids,weights)
print('COMPUTE_CANDIDATE',flush=True)
with torch.no_grad():actual=model(x,ids,weights)
delta=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
stats=dict(tokens=1,max_abs_diff=delta.max().item(),mean_abs_diff=delta.mean().item(),bad_count=(delta>tol).sum().item(),reference_mean=expected.float().abs().mean().item(),passed=bool(torch.allclose(expected,float(),actual.float(),atol=.08,rtol=.08)) if False else bool(torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08)))
print(json.dumps(stats),flush=True)
assert stats['passed']
for _ in range(5):
 a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
 with torch.no_grad():actual=model(x,ids,weights)
 b.record();b.synchronize();print('single_call_gpu_ms',a.elapsed_time(b),flush=True)

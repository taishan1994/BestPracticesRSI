import torch,sys,json,time
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
import reference,glm52_fused_moe_entry as control
from torch.utils.cpp_extension import load
artifact=ROOT/'runs/c07_grouped_lt/forward_build'
native=_import_module_from_library('glm52_grouped_work',str(artifact),True)
oldart=ROOT/'runs/c06_official_control/build';old=_import_module_from_library('glm52_control_c06',str(oldart),True)
assert str(torch.cuda.get_device_properties(0).uuid)=='2a744e7c-1aff-5d3f-4bce-cda377304f9b'
for T in [1,512]:
 ref=reference.Model.__new__(reference.Model);torch.nn.Module.__init__(ref)
 for name,value in dict(T=T,E=256,top_k=8,n_shared=1,H=4096,I=2048).items():setattr(ref,name,value)
 torch.manual_seed(42)
 for name,shape in [('w1_routed',(256,4096,4096)),('w2_routed',(256,4096,2048)),('w1_shared',(1,4096,4096)),('w2_shared',(1,4096,2048))]:
  p=torch.nn.Parameter((torch.randn(shape,device='cuda')*.02).bfloat16());setattr(ref,name,p)
 torch.manual_seed(2026)
 x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
 ids=torch.rand(T,8,device='cuda').mul(256).floor().long()
 corr=control.Model(T,256,8,1,4096,2048).to('cuda').eval();corr.load_state_dict(ref.state_dict(),strict=True);corr._ext=old
 reference.T=T
 print('RUN_REF',T,flush=True)
 torch.manual_seed(T)
 weights=torch.softmax(torch.rand(T,8,device='cuda'),dim=1).bfloat16()
 with torch.no_grad():expected=reference.Model.forward(ref,x,ids,weights)
 print('CONTROL',T,flush=True)
 with torch.no_grad():expected_control=corr(x,ids,weights)
 ordered=torch.argsort(ids.reshape(-1),stable=True);seids=ids.reshape(-1).index_select(0,ordered);counts=torch.bincount(seids,minlength=256).cpu()
 print('FAST',T,flush=True)
 with torch.no_grad():actual=native.grouped_forward(x,ordered.int(),seids,weights.reshape(-1).contiguous(),counts,ref.w1_routed,ref.w2_routed,ref.w1_shared,ref.w2_shared)
 d=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs();dc=(expected_control.float()-actual.float()).abs()
 print(json.dumps({'T':T,'control_diff':dc.max().item(),'max_abs_diff':d.max().item(),'mean_abs_diff':d.mean().item(),'bad_count':(d>tol).sum().item(),'passed':bool(torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08)),'row_samples':actual[0, :3].cpu().tolist(),'ref_samples':expected[0, :3].cpu().tolist(),'active_experts':(counts>0).sum().item()}),flush=True)
 actual2=native.grouped_forward(x,ordered.int(),seids,weights.reshape(-1).contiguous(),counts,ref.w1_routed,ref.w2_routed,ref.w1_shared,ref.w2_shared)
 assert torch.allclose(actual,actual2),'replay or metadata mismatch'
 assert torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08),T

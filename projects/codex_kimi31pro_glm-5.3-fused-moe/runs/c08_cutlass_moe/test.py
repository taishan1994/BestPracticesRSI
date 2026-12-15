import os,sys,torch,json,time
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
import reference,glm52_fused_moe_entry as control
ext=_import_module_from_library('glm52_cutlass_moe',str(ROOT/'runs/c08_cutlass_moe/build'),True)
old=_import_module_from_library('glm52_control_c06',str(ROOT/'runs/c06_official_control/build'),True)
assert str(torch.cuda.get_device_properties(0).uuid)=='2a744e7c-1aff-5d3f-4bce-cda377304f9b'
for T in [1,512,1000,8192]:
 reference.T=T;ref=reference.Model.__new__(reference.Model);torch.nn.Module.__init__(ref)
 for k,v in dict(T=T,E=256,top_k=8,n_shared=1,H=4096,I=2048).items():setattr(ref,k,v)
 torch.manual_seed(42)
 for name,dims in [('w1_routed',(256,4096,4096)),('w2_routed',(256,4096,2048)),('w1_shared',(1,4096,4096)),('w2_shared',(1,4096,2048))]:
  p=torch.nn.Parameter((torch.randn(dims,device='cuda')*.02).bfloat16());setattr(ref,name,p)
 cm=control.Model(T,256,8,1,4096,2048).to('cuda').eval();cm.load_state_dict(ref.state_dict(),strict=True);cm._ext=old
 torch.manual_seed(2026);inputs=[t.to('cuda') for t in reference.get_inputs()];x,ids,weights=inputs
 print('REFERENCE',T,flush=True)
 with torch.no_grad():expect=ref(*inputs)
 with torch.no_grad():check_control=cm(*inputs)
 print('cutlass-purpose-group',T,flush=True)
 packed=torch.argsort(ids.reshape(-1),stable=True);counts=torch.bincount(ids.reshape(-1).index_select(0,packed),minlength=256).int().cpu()
 with torch.no_grad():actual=ext.forward(x,packed.to(torch.int32).contiguous(),counts,weights.reshape(-1).contiguous(),ref.w1_routed,ref.w2_routed,ref.w1_shared,ref.w2_shared)
 d=(actual.float()-expect.float()).abs();tol=.08+.08*expect.float().abs()
 stats=dict(T=T,max_abs_diff=d.max().item(),mean_abs_diff=d.mean().item(),bad_count=(d>tol).sum().item(),control_max_diff=(actual.float()-check_control.float()).abs().max().item(),passed=torch.allclose(actual.float(),expect.float(),atol=.08,rtol=.08),active=int((counts>0).sum()))
 print(json.dumps(stats),flush=True)
 assert stats['passed'],stats
 for _ in range(2):
  with torch.no_grad():actual2=ext.forward(x,packed.to(torch.int32).contiguous(),counts,weights.reshape(-1).contiguous(),ref.w1_routed,ref.w2_routed,ref.w1_shared,ref.w2_shared)
  assert torch.isfinite(actual2).all()
  temp=actual2
 del cm,ref,expect,check_control
 torch.cuda.empty_cache()
print('CUTLASS_FULL_SCREEN_PASS',flush=True)

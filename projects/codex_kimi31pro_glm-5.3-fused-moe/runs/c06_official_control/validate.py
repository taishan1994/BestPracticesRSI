import os,sys,torch,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
import reference
from torch.utils.cpp_extension import _import_module_from_library
art=ROOT/'runs/c06_official_control/build'
ext=_import_module_from_library('glm52_control_c06',str(art),True)
import glm52_fused_moe_entry as sol
print('ARTIFACT',art,hashlib.sha256((art/'glm52_control_c06.so').read_bytes()).hexdigest(),flush=True)
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
for T in [1,512,1000,4096,4127,8192]:
 ref=reference.Model.__new__(reference.Model)
 torch.nn.Module.__init__(ref)
 for attr,value in dict(T=T,E=256,top_k=8,n_shared=1,H=4096,I=2048).items():
  setattr(ref,attr,value)
 torch.manual_seed(42)
 for name,dims in [('w1_routed',(ref.E,2*ref.I,ref.H)),('w2_routed',(ref.E,ref.H,ref.I)),('w1_shared',(1,2*ref.I,ref.H)),('w2_shared',(1,ref.H,ref.I))]:
  value=(torch.randn(dims,device='cuda',dtype=torch.float32)*.02).bfloat16()
  setattr(ref,name,torch.nn.Parameter(value))
 model=sol.Model(T,256,8,1,4096,2048).to('cuda').eval()
 model.load_state_dict(ref.state_dict(),strict=True)
 model._ext=ext
 torch.manual_seed(2026)
 inputs=[tensor.to('cuda') for tensor in reference.get_inputs()]
 reference.T=T
 torch.manual_seed(2026)
 inputs=[tensor.to('cuda') for tensor in reference.get_inputs()]
 print('REFERENCE',T,flush=True)
 with torch.no_grad():expected=ref(*inputs)
 print('CANDIDATE',T,flush=True)
 with torch.no_grad():actual=model(*inputs)
 diff=(expected.float()-actual.float()).abs()
 tol=.08+.08*expected.float().abs()
 stats=dict(T=T,max_abs_diff=diff.max().item(),mean_abs_diff=diff.mean().item(),bad_count=(diff>tol).sum().item(),ref_mean=expected.float().abs().mean().item(),passed=bool(torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08)))
 print(json.dumps(stats),flush=True)
 assert stats['passed'],T
 del ref,model,inputs,actual,expected,diff,tol
 torch.cuda.empty_cache()
print('ALL_SCREEN_SHAPES_PASS',flush=True)

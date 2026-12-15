import os,sys,torch,time,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'))
sys.path.insert(0,str(ROOT/'kernels'))
import reference
from glm52_fuse_interface import Model
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
print('Selected physical GPU 5, UUID',torch.cuda.get_device_properties(0).uuid,flush=True)
ref=reference.Model.__new__(reference.Model);torch.nn.Module.__init__(ref)
T=1;ref.T,ref.E,ref.top_k,ref.n_shared,ref.H,ref.I=T,256,8,1,4096,2048
torch.manual_seed(42)
for name,dims in [('w1_routed',(256,4096,4096)),('w2_routed',(256,4096,2048)),('w1_shared',(1,4096,4096)),('w2_shared',(1,4096,2048))]:
 p=torch.nn.Parameter((torch.randn(dims,device='cuda',dtype=torch.float32)*.02).bfloat16());setattr(ref,name,p)
 print('weight generated',name,flush=True)
candidate=Model(*reference.get_init_inputs()).to('cuda').eval();candidate.load_state_dict(ref.state_dict(),strict=True)
torch.manual_seed(123)
x=torch.randn((T,4096),dtype=torch.bfloat16,device='cuda')
ids=torch.randint(0,256,(T,8),device='cuda',dtype=torch.int64)
weights=torch.rand((T,8),device='cuda',dtype=torch.bfloat16)
with torch.no_grad():
 expected=ref(x,ids,weights)
 print('INITIALIZE_NATIVE',flush=True)
 print('START_CANDIDATE',flush=True)
 actual=candidate(x,ids,weights)
print('DONE',flush=True)
diff=(expected.float()-actual.float()).abs();tol=.08+.08*expected.float().abs()
assert torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08)
for _ in range(3):
 t=torch.cuda.Event(True);u=torch.cuda.Event(True);t.record();actual=candidate(x,ids,weights);u.record();u.synchronize();print('MS',t.elapsed_time(u),flush=True)

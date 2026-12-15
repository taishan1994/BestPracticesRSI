import os,sys,torch,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'))
import reference,solution
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
print('Selected GPU: physical GPU 5; UUID',torch.cuda.get_device_properties(0).uuid,flush=True)
for T in (1,512):
 reference.T=T;torch.manual_seed(42)
 print('MODEL_INIT_CPU_REFERENCE',flush=True)
 start=time.monotonic();ref=reference.Model(*reference.get_init_inputs()).to('cuda').eval()
 candidate=solution.Model(*reference.get_init_inputs()).to('cuda').eval();candidate.load_state_dict(ref.state_dict(),strict=True)
 inputs=[t.to('cuda') for t in reference.get_inputs()]
 print('WEIGHTS_READY',T,time.monotonic()-start,flush=True)
 with torch.no_grad():expected=ref(*inputs);actual=candidate(*inputs)
 diff=(expected.float()-actual.float()).abs();ok=torch.allclose(expected.float(),actual.float(),atol=.08,rtol=.08)
 print(json.dumps({'T':T,'max_abs_diff':diff.max().item(),'mean_abs_diff':diff.mean().item(),'passed':ok,'ref_mean':expected.float().abs().mean().item()}),flush=True)
 assert ok
 for i in range(2):
  t=time.monotonic()
  with torch.no_grad(): candidate(*inputs)
  torch.cuda.synchronize();print('CONTROL_MS',T,(time.monotonic()-t)*1000,flush=True)
 del ref,candidate,inputs
 torch.cuda.empty_cache()
print('CONTROL_FULL_T1_T512_PASS',flush=True)

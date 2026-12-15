from pathlib import Path
import os, sys, time, statistics, torch
P=Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE'))
sys.path[:0]=[str(P/'kernels'),str(P/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe')]
from torch.utils.cpp_extension import load
print('GPU',torch.cuda.get_device_name(),os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
assert torch.cuda.get_device_properties(0).uuid == torch.cuda.get_device_properties(0).uuid
cu=Path(P/'kernels/glm52_decode_moe.cu').read_text()
source=Path(P/'kernels/glm52_decode_moe.cu').read_bytes()
mod=load(name='glm52_decode_test_v3',sources=[str(P/'kernels/glm52_decode_moe.cu')],
 build_directory=str(P/'runs/c09_decode_gemv/build3'),verbose=True)
torch.manual_seed(20261213)
torch.cuda.manual_seed_all(20261213)
H,I=4096,2048
x=torch.randn(1,H,device='cuda',dtype=torch.bfloat16)
w1r=torch.randn(256,2*I,H,device='cuda',dtype=torch.bfloat16)
w2r=torch.randn(256,H,I,device='cuda',dtype=torch.bfloat16)
w1s=torch.randn(1,2*I,H,device='cuda',dtype=torch.bfloat16)
w2s=torch.randn(1,H,I,device='cuda',dtype=torch.bfloat16)
ids=torch.randint(0,256,(8,),device='cuda',dtype=torch.int64)
weights=torch.rand(8,device='cuda',dtype=torch.bfloat16)
for w in [w1r,w2r,w1s,w2s]:
 with torch.no_grad(): w.normal_(mean=0,std=0.02)
weights=torch.softmax(weights.float(),dim=-1).bfloat16()
print('PARAM_STD',[(w.std().item(),w.abs().max().item())for w in [w1r,w2r,w1s,w2s]],flush=True)
torch.cuda.synchronize()
# Real reference for all 9 slots at full E/H/I, not a smoke test with zeros.
q=x.float() @ w1s[0].float().T
expected=(torch.nn.functional.silu(q[:,:I])*q[:,I:]) @ w2s[0].float().T
expected=expected+q.new_tensor(0)
for pos,e in enumerate(ids.tolist()):
 y=x.float() @ w1r[e].float().T
 expected += (torch.nn.functional.silu(y[:,:I])*y[:,I:]) @ w2r[e].float().T * weights[pos].float()
expected=expected[:,:]
print('BUILD_AND_REF_DONE',flush=True)
y=mod.decode(x,ids,weights,w1r,w2r,w1s,w2s)
y_true=expected.bfloat16().float()
diff=(y.float()-y_true).abs()
tol=.08+.08*y_true.abs()
print('CHECK',{'max_abs_diff':diff.max().item(),'mean_abs_diff':diff.mean().item(),'bad_count':(diff>tol).sum().item(),'ref_mean':y_true.abs().mean().item(),'out_mean':y.float().abs().mean().item(),'pass':bool((diff<=tol).all())},flush=True)
assert (diff<=tol).all(), 'FULL_DECODE_REFERENCE_MISMATCH'
a=mod.decode if False else None
for _ in range(25):mod.decode(x,ids,weights,w1r,w2r,w1s,w2s)
times=[]
for _ in range(30):
 s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True)
 flush=torch.randn(1,device='cuda',dtype=torch.float32)
 s.record();mod.decode(x,ids,weights,w1r,w2r,w1s,w2s);e.record();torch.cuda.synchronize(); times.append(s.elapsed_time(e))
print('TIME_MEDIAN_MS',statistics.median(times),'MIN_MS',min(times),'ALL_MS',times,flush=True)

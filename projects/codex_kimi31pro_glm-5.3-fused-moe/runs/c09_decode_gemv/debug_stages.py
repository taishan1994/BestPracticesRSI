from pathlib import Path
import torch
from torch.utils.cpp_extension import load
P=Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE'))
S=P/'kernels/glm52_decode_moe.cu'
mod=load(name='glm52_decode_test_v3',sources=[str(S)],build_directory=str(P/'runs/c09_decode_gemv/build3'),verbose=False)
torch.manual_seed(20261213); H,I=4096,2048
x=torch.randn(1,H,device='cuda',dtype=torch.bfloat16)
w1r=torch.randn(256,2*I,H,device='cuda',dtype=torch.bfloat16)
w2r=torch.randn(256,H,I,device='cuda',dtype=torch.bfloat16)
w1s=torch.randn(1,2*I,H,device='cuda',dtype=torch.bfloat16)
w2s=torch.randn(1,H,I,device='cuda',dtype=torch.bfloat16)
ids=torch.randint(0,256,(8,),device='cuda',dtype=torch.int64)
rw=torch.rand(8,device='cuda',dtype=torch.bfloat16)
out=mod.decode(x,ids,rw,w1r,w2r,w1s,w2s)
print('IDS',ids.tolist())
actual=out.float()
sumout=torch.zeros(1,H,device="cuda")
for slot in range(9):
 e=ids[slot].item() if slot<8 else 0
 w1=w1r[e].float() if slot<8 else w1s[0].float()
 w2=w2r[e:e+1].float() if slot<8 else w2s[0].float()
 gu=x.float() @ w1.T
 hidden=torch.nn.functional.silu(gu[0,:I])*gu[:,I:]
 reference=hidden @ w2[0].float().T if slot<8 else hidden @ w2.float().T
 contrib=reference*(rw[slot].float() if slot<8 else 1.)
 sumout += contrib
 print('slot',slot,'expert',e,'expected_sample',reference[0,:4].tolist(),'expected_abs',float(reference.abs().mean()),'gu_sample',gu[0,:4].tolist())
diff=(actual-sumout).abs()
vals,idx=torch.topk(diff,8)
print('MAXERR',list(zip(vals.tolist(),idx.tolist(),actual.flatten()[idx].tolist(),sumout.flatten()[idx].tolist())))
ref=(sumout).bfloat16().float()
print('SUM_MAXDIFF', (actual-ref).abs().max().item(),'SUMMEANDIFF',(actual-ref).abs().mean().item(),'ACTUAL_std',actual.std().item(),'REF_STD',ref.std().item())
# Also compare a fully accumulated actual to the reference the prior prototype used.
x=x.cpu();XX={'hi':2}
print('ids_cpu_route',ids.cpu().tolist())

import torch
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[2]
ext=load('glm52_grouped_v1',sources=[str(root/'kernels/glm52_fused_moe_grouped.cu')],build_directory=str(root/'runs/c02/final-fast-build'),extra_cuda_cflags=['-O3'],extra_ldflags=['-lcublas'],verbose=True)
torch.manual_seed(1);T=1
x=torch.randn((T,4096),device='cuda',dtype=torch.bfloat16);ids=torch.arange(8,device='cuda').reshape(1,8);w=torch.rand((T,8),device='cuda',dtype=torch.bfloat16)
w1=(torch.randn((256,4096,4096),device='cuda')*.02).bfloat16();w2=(torch.randn((256,4096,2048),device='cuda')*.02).bfloat16()
y,r,o=ext.routed(x,ids,w1,w2)
ref=[]
for i,e in enumerate(ids[0]):
 gu=x@w1[e].T;h=ext.activate(gu);ref.append(h@w2[e].T)
ref=torch.stack(ref)
print('ROUTED', (y-ref).float().abs().max().item(), y.float().abs().mean().item(),ref.float().abs().mean().item(),flush=True)
shared=ext.activate(x@w1[0].T)@w2[0].T
out=ext.reduce_output(shared,y,r,w.reshape(-1))
expected=(shared.float()[None,:,:] + ref.float()*w[0,:,None].transpose(0,1)[None,None] if False else shared.float())
for i,e in enumerate(ids[0]):expected=expected+ref[i].float()*w[0,i]
expected=expected.bfloat16()
delta=(expected.float()-out.float()).abs();print('OUTPUT',delta.max().item(),delta.mean().item(),(delta>(.08+.08*expected.float().abs())).sum().item(),flush=True)
assert torch.allclose(expected,out,atol=.08,rtol=.08)
for i in range(3):
 start=torch.cuda.Event(True);stop=torch.cuda.Event(True);start.record();out=ext.reduce_output(shared,y,r,w.reshape(-1));stop.record();stop.synchronize();print('FINAL_REDUCE_MS',start.elapsed_time(stop),flush=True)

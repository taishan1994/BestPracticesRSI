import torch, torch.nn.functional as F, time
H,I=4096,2048
w1=torch.empty(H,2*I,device='cuda',dtype=torch.bfloat16).normal_()
w2=torch.empty(I,H,device='cuda',dtype=torch.bfloat16).normal_()
for m in [1,512,1000,4096,4127,8192]:
  try:
    x=torch.randn(m,H,device='cuda',dtype=torch.bfloat16)
    gs=x@w1
    sh=F.silu(gs[:,:I])*gs[:,I:]
    out=sh@w2
    torch.cuda.synchronize()
    print('shared_m',m,'success',out.shape,flush=True)
    del x,gs,sh,out
  except Exception as e:
    print('shared_m',m,'ERROR',repr(e),flush=True)
    break

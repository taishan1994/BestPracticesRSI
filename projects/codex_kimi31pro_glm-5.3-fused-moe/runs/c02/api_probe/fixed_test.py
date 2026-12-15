import os,sys,torch
from torch.utils.cpp_extension import load
from pathlib import Path
root=Path(__file__).resolve().parent
ext=load('glm52_group_nn_t',sources=[str(root/'probe_fixed.cu')],build_directory=str(root),extra_ldflags=['-lcublas'],verbose=False)
for rows,k,m in [([1,1],8,6),([1],8,6),([2,4],8,6),([1,5],64,128),([128,16],2048,4096),([1,1],4096,4096)]:
 b=len(rows);x=torch.randn((sum(rows),k),dtype=torch.bfloat16,device='cuda')
 w=torch.randn((b,m,k),dtype=torch.bfloat16,device='cuda')
 y=ext.grouped(x,w,torch.tensor(rows))[0]
 ref=torch.cat([x[sum(rows[:i]):sum(rows[:i+1])]@w[i].T for i in range(b)]).bfloat16()
 error=(y.float()-ref.float()).abs().max().item()
 print(dict(rows=rows,k=k,m=m,max_abs_diff=error),flush=True)
 assert torch.allclose(y.float(),ref.float(),atol=.15,rtol=.05)
print('GROUPED_NUMERIC_PASS',flush=True)

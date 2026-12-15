import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library

assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
root=Path(__file__).resolve().parents[1]
m=_import_module_from_library('glm52_c50_shared_overlap', str(root/'c50_shared_overlap/build'), True)
m.shared_toggle(1)
T=int(os.environ.get('T', '512'))
torch.manual_seed(8021+T)
x=torch.randn(T,4096,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
v,ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices if False else torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
weights=torch.softmax(v,-1).bfloat16()
order=torch.argsort(ids.reshape(-1),stable=True)
counts=torch.bincount(ids.reshape(-1)[order],minlength=256).int().cpu()
args=(x,order.int().contiguous(),counts,weights.reshape(-1).contiguous(),w1,w2,s1,s2)
# Preload the fixed module once; add real GPU work, not CPU input preparation to the profile.
for _ in range(3):
 m.forward(*args)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(3):
 with torch.profiler.record_function('C50_complete_step'):
  m.forward(*args)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],record_shapes=True,schedule=None) as p:
 with torch.profiler.record_function('C50_transform_steps'):
  m.forward(*args)
torch.cuda.synchronize()
last = Path(__file__).parent
(last/'torch-profiler-top.txt').write_text(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=70))
p.export_chrome_trace(str(last/'proc-trace.json'))
print('args starts row max',int(counts.max()),'T',T)
with open(last/'torch-profiler-top.txt') as f:
 print(f.read())

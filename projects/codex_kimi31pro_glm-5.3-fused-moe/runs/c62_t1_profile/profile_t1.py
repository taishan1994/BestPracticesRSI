from pathlib import Path
import os,torch,statistics
from torch.utils.cpp_extension import _import_module_from_library
assert os.getenv('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLMlayouts'))
root=Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE/runs'))
a=_import_module_from_library('glm52_c61_adaptive_n256',str(root/'c61_adaptive_n256/build_corrected'),True)
T=1;H=4096;I=2048
torch.manual_seed(62)
x=torch.randn(1,H,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(256,2*I,H,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,H,I,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,2*I,H,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,H,I,device='cuda',dtype=torch.bfloat16)*.02
v,ids=torch.topk(torch.randn(1,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1)
weights=torch.softmax(v,-1).bfloat16()
args=(x,ids,weights,w1,w2,s1,s2)
for _ in range(8):a.decode(*args)
torch.cuda.synchronize()
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def timing(fn):
 values=[]
 for _ in range(25):
  flush.zero_();torch.cuda.synchronize()
  u=torch.cuda.Event(True);v=torch.cuda.Event(True)
  u.record();o=fn();v.record();v.synchronize()
  assert o.isfinite().all();values.append(u.elapsed_time(v))
 return statistics.median(values),values
for _ in range(3):print('C61median_ms',timing(lambda:a.decode(*args)),flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
 with torch.profiler.record_function('C61_decode'):
  a.decode(*args)
 torch.cuda.synchronize()
p.export_chrome_trace(str(root/'c62_t1_profile/proc-trace.json'))
print(pr.key_averages().table(sort_by='self_cuda_time_total',row_limit=35),flush=True)
write=open(root/'c62_t1_profile/torch-profiler-top.txt','w')
write.write(pr.key_averages().table(sort_by='self_cuda_time_total',row_limit=35))
write.close()

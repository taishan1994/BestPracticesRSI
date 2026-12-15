import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).parent
ext=_import_module_from_library('glm52_c61_adaptive_n256',str(p.parent/'c61_adaptive_n256/build_corrected'),True)
torch.manual_seed(2026)
T,H,I=1,4096,2048
x=torch.randn(T,H,dtype=torch.bfloat16,device='cuda')
ids=torch.topk(torch.randn(T,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
weights=torch.softmax(torch.randn(T,8,device='cuda'),-1).bfloat16()
w1=torch.randn(256,2*I,H,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,H,I,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,2*I,H,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,H,I,device='cuda',dtype=torch.bfloat16)*.02
args=(x,ids,weights,w1,w2,s1,s2)
for _ in range(10):ext.decode(*args)
torch.cuda.synchronize()
flush=torch.empty(32*1024*1024,device='cuda',dtype=torch.float32)
vals=[]
for i in range(25):
 flush.zero_();torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=ext.decode(*args);b.record();b.synchronize();assert o.isfinite().all();vals.append(a.elapsed_time(b))
print('T1_CUDA_EVENTS',statistics.median(vals),flush=True)
print('SAMPLES',vals,flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as profile:
 with torch.profiler.record_function('T1_decode_sequence'):
  ext.decode(*args)
 torch.cuda.synchronize()
profile.export_chrome_trace(str(p/'proc-trace.json'))
text=profile.key_averages().table(sort_by='self_cuda_time_total',row_limit=35)
(p/'profiler-top.txt').write_text(text)
print(text,flush=True)

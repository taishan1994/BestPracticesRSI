import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.getenv('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
run=Path(__file__).resolve().parent
parent=_import_module_from_library('glm52_c61_adaptive_n256',str(run.parent/'c61_adaptive_n256/build_corrected'),True)
torch.manual_seed(2026)
x=torch.randn(1,4096,dtype=torch.bfloat16,device='cuda',format='bf16') if False else torch.randn(1,4096,dtype=torch.bfloat16,device='cuda')
ids=torch.topk(torch.randn(1,256,device='cuda')+torch.linspace(.3,0.,256,device='cuda'),8,-1).indices
wts=torch.softmax(torch.randn(1,8,device='cuda'),-1).bfloat16()
w1=torch.randn(256,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
w2=torch.randn(256,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
s1=torch.randn(1,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
s2=torch.randn(1,4096,2048,device='cuda',dtype=torch.bfloat16)*.02
args=(x,ids,wts,w1,w2,s1,s2)
for _ in range(10):parent.decode(*args)
torch.cuda.synchronize();flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
times=[]
for _ in range(25):
 flush.zero_();torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=parent.decode(*args);b.record();b.synchronize();assert o.isfinite().all();times.append(a.elapsed_time(b))
print('C61 T1 CUDA-event median ms',statistics.median(times),'values',times,flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
 with torch.profiler.record_function('T1_decode_complete'):
  parent.decode(*args)
 torch.cuda.synchronize()
(profiler).export_chrome_trace(str((run/'profile-trace.json').resolve()))
(run/'profiler-table.txt').write_text(profiler.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
print(profiler.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))

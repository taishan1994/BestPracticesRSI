import torch, sys, time, statistics
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
P=Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE'))
sys.path[:0]=[str(P/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(P/'benchmarks')]
import reference
print('GPU',torch.cuda.get_device_name(),flush=True)
print('UUID',os.environ.get('CUDA_VISIBLE_DEVICES') if 'os' in globals() else '',flush=True)
import os
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
ext=_import_module_from_library('glm52_cutlass_moe', str(Path.home()/'.cache/glm52_rsi/cutlass_moe_c08'), True)
args=(256,22957 if False else 256,)
weights=[]
for dims in [(256,4096,4096),(256,4096,2048),(1,4096,4096),(1,4096,2048)]:
 weights.append(torch.randn(dims,device='cuda',dtype=torch.bfloat16).normal_(0.02))
x=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
ids=torch.randint(0,256,(1,8),device='cuda',dtype=torch.int64)
w=torch.softmax(torch.randn(1,8,device='cuda'),dim=-1).bfloat16()
ordered=torch.argsort(ids.reshape(-1),stable=True)
counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
def fn():
 return ext.forward(x,ordered.to(torch.int32).contiguous(),counts,w.reshape(-1).contiguous(),*weights)
for _ in range(15):fn()
torch.cuda.synchronize()
y=fn().clone()
for _ in range(5):
 t=time.perf_counter()
 ordered=torch.argsort(ids.reshape(-1),stable=True)
 torch.cuda.synchronize();a=time.perf_counter()
 counts=torch.bincount(ids.reshape(-1).index_select(0,ordered),minlength=256).int().cpu()
 torch.cuda.synchronize();b=time.perf_counter()
 fn();torch.cuda.synchronize();c=time.perf_counter()
 print('SPLIT_MS', (a-t)*1000,(b-a)*1000,(c-b)*1000,flush=True)
times=[]
for _ in range(25):
 l2=torch.randn(128*1024*1024, device='cuda',dtype=torch.float32)
 a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True); q=time.perf_counter();a.record();fn();b.record();b.synchronize();q2=time.perf_counter(); times.append(a.elapsed_time(b))
 print('MS', times[-1], 'CPU', (q2-q)*1000,flush=True)
print('MEDIAN', statistics.median(times), 'MEAN_OUTPUT', y.float().abs().mean().item(),flush=True)
torch.cuda.cudart().cudaProfilerStart()
fn()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()

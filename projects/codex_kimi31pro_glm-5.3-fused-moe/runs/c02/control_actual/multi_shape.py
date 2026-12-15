import os,sys,torch,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(ROOT/'kernels')]
from torch.utils.cpp_extension import _import_module_from_library
ext=_import_module_from_library('glm52_control_v2',str(ROOT/'runs/c02/control_build'),True)
import glm52_fuse_interface as module
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
for T in [1,512,1000,4096,4127,8192]:
 torch.manual_seed(42)
 model=module.Model(T,256,8,1,4096,2048).to('cuda').eval();model._ext=ext
 with torch.no_grad():
  for parameter in model.parameters():parameter.normal_(0,.02)
 # Replay the same expert weights down to all shapes for test representative.
 torch.manual_seed(2026)
 x=torch.randn(T,4096,dtype=torch.bfloat16,device='cuda')
 logs=torch.randn(T,256,device='cuda')+torch.linspace(.2,0,256,device='cuda').unsqueeze(0)
 vals,ids=torch.topk(logs,8,dim=-1)
 weights=torch.softmax(vals,-1).bfloat16()
 start=time.monotonic()
 for i in range(3):
  with torch.no_grad():model(x,ids,weights)
  torch.cuda.synchronize()
 init_elapsed=time.monotonic()-start
 timings=[]
 for i in range(15):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True)
  torch.cuda.manual_seed_all(2026);l2=torch.randn(256*1024*1024//4,device='cuda',dtype=torch.float32)
  a.record()
  with torch.no_grad():model(x,ids,weights)
  b.record();b.synchronize();timings.append(a.elapsed_time(b))
 import statistics
 tfs=T*9*6*4096*2048/(statistics.median(timings)*1e9)
 result=dict(tokens=T,warmup_ms=init_elapsed,median_ms=statistics.median(timings),all_ms=timings,tflops=tfs,fraction=tfs/500,weights='same T-specific in-memory model, no zero weights',hardware='physical GPU5',clock_protocol='unlocked actual clocks; not same-frequency qualifying')
 print(json.dumps(result),flush=True)

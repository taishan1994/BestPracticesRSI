import sys, runpy, os, faulthandler, signal
from pathlib import Path
faulthandler.register(signal.SIGUSR2,file=sys.stderr,all_threads=True)
import torch
PROJECT=Path(__file__).resolve().parents[2]
PROBLEM=PROJECT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'
sys.path[:0]=[str(PROJECT/'benchmarks'),str(PROBLEM)]
print('GPU_UUID',os.environ.get('CUDA_VISIBLE_DEVICES'),torch.cuda.get_device_properties(0).uuid,flush=True)
from torch.utils.cpp_extension import _import_module_from_library
Native=_import_module_from_library('glm925_dual_tiles',str(Path.home()/'.cache/glm52_rsi/cutlass_dual_ctas'),True)
import solution
solution.Model._load_native=lambda self:setattr(self,'_ext',Native)
def progress(frame,event,arg):
 if frame.f_code.co_filename.endswith('/check.py') and event=='line' and frame.f_lineno in (59,64,67,71,73,74,81,84,88,89,92,97):
  print('OFFICIAL',frame.f_lineno,'shape',frame.f_locals.get('shape_idx'),'seed',frame.f_locals.get('seed'),'case',getattr(frame.f_locals.get('case',''),'name','-'),flush=True)
 return progress
sys.settrace(progress)
try:
 runpy.run_path(str(PROJECT/'runs/c06_official_control/check.py'),run_name='__main__')
finally:
 sys.settrace(None)

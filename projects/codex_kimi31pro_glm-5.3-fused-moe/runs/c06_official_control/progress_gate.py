"""Progress instrumentation around the unchanged frozen official checker."""
import sys, runpy, os, faulthandler
import signal
faulthandler.register(signal.SIGUSR2,file=sys.stderr,all_threads=True)
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[2].resolve()
PROBLEM=PROJECT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'
sys.path[:0]=[str(PROJECT/'benchmarks'),str(PROBLEM)]
import reference
from torch.utils.cpp_extension import _import_module_from_library
Native=_import_module_from_library('glm52_control_c06',str(PROJECT/'runs/c06_official_control/build'),True)
print('UNMODIFIED CHECK: independently built native library preloaded',Native,flush=True)
print('CUDA_DEVICE_MASK',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
import solution
def cold(self):
 self._ext=Native
solution.Model._load_native=lambda self:setattr(self,'_ext',Native)
def update_progress(frame,event,arg):
 if not frame.f_code.co_filename.endswith('/check.py'):
  return
 if event=='line' and frame.f_lineno in (59,60,63,64,65,66,67,70,71,73,74,78,79,81,84,92,97):
  print('OFFICIAL',frame.f_lineno,'shape',frame.f_locals.get('shape_idx'),'seed',frame.f_locals.get('seed','-'),'case',getattr(frame.f_locals.get('case',''), 'name','-'),flush=True)
 return update_progress
sys.settrace(update_progress)
try:
 runpy.run_path(str(PROJECT/'runs/c06_official_control/check.py'),run_name='__main__')
finally:
 sys.settrace(None)

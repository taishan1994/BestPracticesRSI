"""Progress-only tracing for the unchanged official benchmark."""
import sys,runpy,os,faulthandler,signal
from pathlib import Path
faulthandler.register(signal.SIGUSR2,file=sys.stderr,all_threads=True)
P=Path(__file__).resolve().parents[2].resolve()
PROBLEM=P/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'
sys.path[:0]=[str(PROBLEM),str(P/'benchmarks')]
CHECK=(PROBLEM/'check.py').resolve()
def trace(frame,event,arg):
 if frame.f_code.co_filename!=str(CHECK):return trace
 if event=='call':print('CHECK_MAIN_STARTED',flush=True)
 if event=='line':
  L=frame.f_locals
  print('LINE',frame.f_lineno,'shape',L.get('shape_idx','-'),'seed',L.get('seed','-'),'case',getattr(L.get('case',''),'name','-'),flush=True)
 return trace
print('RUN',CHECK,'MASK',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
os.chdir(PROBLEM)
sys.settrace(trace)
try:runpy.run_path(str(CHECK),run_name='__main__')
finally:sys.settrace(None)

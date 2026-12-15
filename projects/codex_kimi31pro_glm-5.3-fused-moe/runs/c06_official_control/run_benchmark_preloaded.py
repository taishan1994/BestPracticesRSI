"""Runs the unmodified official benchmark with the project's frozen native build.
No evaluator reference, checker logic or score denominator is changed.
"""
import runpy, sys
from pathlib import Path
from torch.utils.cpp_extension import _import_module_from_library
PROJECT=Path(__file__).resolve().parents[2]
PROBLEM=PROJECT/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'
sys.path[:0]=[str(PROBLEM),str(PROJECT/'benchmarks')]
import solution
class FrozenNative:
 def ensure(self):
  return _import_module_from_library('glm52_control_c06',str(PROJECT/'runs/c06_official_control/build'),True)
solution.Model._load_native=lambda self:setattr(self,'_ext',FrozenNative().ensure())
check=PROJECT/'runs/c06_official_control/benchmark.py'
runpy.run_path(str(check),run_name='__main__')

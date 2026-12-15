"""One-source, SM120 native extension loader for GLM fused MoE."""
from pathlib import Path
from torch.utils.cpp_extension import load, _import_module_from_library

class NativeLoader:
 def __init__(self):
  self._ext=None
 def _load(self):
  if self._ext is None:
   here=Path(__file__).resolve()
   build=Path.home()/'.cache'/'glm52_rsi'/'control_c06'
   build.mkdir(parents=True,exist_ok=True)
   self._ext=load(name='glm52_control_c06',
    sources=[str(here.with_name('glm52_fused_moe_solution_v2.cu'))],
    build_directory=str(build),extra_cflags=['-O3','-std=c++17'],
    extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],
    verbose=True)
  return self._ext
 def ensure(self):
  return self._load()
 def named(self):
  return 'glm52_control_c06'
 def root(self):
  return Path(__file__).resolve()

class ModelMixin:
 def _load_native(self):
  self._ext=self._loader.ensure()

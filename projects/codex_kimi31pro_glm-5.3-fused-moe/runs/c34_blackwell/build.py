from pathlib import Path
from torch.utils.cpp_extension import load


here=Path(__file__).resolve().parent
load(name='glm52_c34_blackwell',sources=[str(here/'probe.cu')],build_directory=str(here/'build'),verbose=True,
 extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include'),
  str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/tools/util/include')],
 extra_ldflags=['-lcuda'],
 extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DCUTLASS_DEBUG_TRACE_LEVEL=1',
 '-gencode','arch=compute_120a,code=sm_120a'])

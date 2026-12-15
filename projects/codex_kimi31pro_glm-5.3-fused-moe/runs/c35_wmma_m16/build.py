from pathlib import Path
from torch.utils.cpp_extension import load

here=Path(__file__).resolve().parent
load(name='glm52_wmma_m16',sources=[str(here/'probe.cu')],build_directory=str(here/'build'),verbose=True,
 extra_cflags=['-O3','-std=c++17'],
 extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'])

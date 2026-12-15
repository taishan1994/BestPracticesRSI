from pathlib import Path
from torch.utils.cpp_extension import load

here=Path(__file__).resolve().parent
load(name='glm52_c29_parallel_direct', sources=[str(here/'variant.cu')],
     build_directory=str(here/'build'), with_cuda=True,
     extra_cflags=['-O3','-std=c++17'],
     extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-gencode','arch=compute_120,code=sm_120'],
     extra_ldflags=['-lcublas'],verbose=True)

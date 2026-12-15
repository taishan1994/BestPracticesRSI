from pathlib import Path
from torch.utils.cpp_extension import load

here = Path(__file__).resolve().parent
load(name='glm52_c21_wide_warps', sources=[str(here/'variant.cu')],
     build_directory=str(here/'build'), with_cuda=True,
     extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],
     extra_cflags=['-O3', '-std=c++17'],
     extra_cuda_cflags=['-O3', '-std=c++17', '--expt-relaxed-constexpr', '-gencode', 'arch=compute_120,code=sm_120'],
     verbose=True)

from pathlib import Path
from torch.utils.cpp_extension import load

here = Path(__file__).resolve().parent
load(name='glm52_c32_uniform_grouped', sources=[str(here/'variant.cu')],
     extra_ldflags=['-lcublas'],
     build_directory=str(here/'build'), with_cuda=True,
     extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],
     extra_cflags=['-O3', '-std=c++17'],
     extra_cuda_cflags=['-O3', '-std=c++17', '--expt-relaxed-constexpr', '-DUSE_CUBLAS_GROUPED', '-gencode', 'arch=compute_120,code=sm_120'],
     verbose=True)

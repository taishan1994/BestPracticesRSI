from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent
(p/'build2').mkdir(exist_ok=True)
load(name='glm52_c44_vectorize2',sources=[str(p/'variant.cu')],build_directory=str(p/'build2'),extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED','-lineinfo','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

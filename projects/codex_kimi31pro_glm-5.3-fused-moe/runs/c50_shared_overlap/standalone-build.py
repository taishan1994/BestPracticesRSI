from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/'standalone-build';b.mkdir(exist_ok=True)
load(name='glm52_c50_single_native',sources=[str(p/'standalone.cu')],build_directory=str(b),extra_include_paths=[str(p.parents[3]/'third_party/cutlass-4.3.5/include')],extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

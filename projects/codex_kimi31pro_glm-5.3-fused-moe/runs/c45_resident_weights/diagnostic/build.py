from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/"both_build";b.mkdir(exist_ok=True)
load(name="glm52_both_kernels",sources=[str(p/"both.cu")],build_directory=str(b),extra_cflags=["-O3","-std=c++17"],extra_cuda_cflags=["-O3","-std=c++17","--expt-relaxed-constexpr","-lineinfo","-gencode","arch=compute_120,code=sm_120"],verbose=True)

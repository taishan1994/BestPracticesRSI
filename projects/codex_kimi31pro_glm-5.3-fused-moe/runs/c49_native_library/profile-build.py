from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/'build';b.mkdir(exist_ok=True)
load(name='glm52_c49_native_blas',sources=[str(p/'probe.cu')],build_directory=str(b),extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

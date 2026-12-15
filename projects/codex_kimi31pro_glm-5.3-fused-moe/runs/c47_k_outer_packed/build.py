from pathlib import Path
from torch.utils.cpp_extension import load
import os
p=Path(__file__).resolve().parent;b=p/'build';b.mkdir(exist_ok=True)
load(name='glm52_c47_k_outer',sources=[str(p/'variant.cu')],build_directory=str(b),extra_include_paths=[str(p.parents[3]/'third_party/cutlass-4.3.5/include')],extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','-lineinfo','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=bool(int(os.environ.get('VERBOSE', '0'))))

from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent
(p/'transpose_build').mkdir(exist_ok=True)
load(name='glm52_c57_transpose',sources=[str(p/'transpose_routed.cu')],build_directory=str(p/'transpose_build'),
 extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

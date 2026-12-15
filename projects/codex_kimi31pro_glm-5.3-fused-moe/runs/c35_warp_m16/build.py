from pathlib import Path
from torch.utils.cpp_extension import load

here=Path(__file__).resolve().parent
load(name='glm52_c35_warp_m16',sources=[str(here/'probe.cu')],build_directory=str(here/'build'),verbose=True,
 extra_cflags=['-O3','-std=c++17'],
 extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'])

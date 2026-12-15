from pathlib import Path
from torch.utils.cpp_extension import load

here=Path(__file__).resolve().parent
load(name='glm52_feature_major',sources=[str(here/'probe.cu')],build_directory=str(here/'build'),with_cuda=True,verbose=True,
 extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'])

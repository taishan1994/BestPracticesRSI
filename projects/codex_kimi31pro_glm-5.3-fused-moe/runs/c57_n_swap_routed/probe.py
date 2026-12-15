import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
load(name='glm52_c57_n_swap',sources=[str(Path(__file__).with_name('variant.cu'))],build_directory=str(Path(__file__).parent/'build'),
 extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],
 extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

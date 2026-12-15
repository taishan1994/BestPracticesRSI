from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/'instrument2';b.mkdir(exist_ok=True)
load(name='glm52_c44_instrument2',sources=[str(p/'variant.cu')],build_directory=str(b),extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],extra_cflags=['-O0','-std=c++17','-g'],extra_cuda_cflags=['-O0','-std=c++17','-g','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)

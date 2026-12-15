from pathlib import Path
from torch.utils.cpp_extension import load
p=Path(__file__).resolve().parent;b=p/'build';b.mkdir(exist_ok=True)
import sys
name=sys.argv[1] if len(sys.argv)>1 else 'glm52_c48_row_reuse'
load(name=name,sources=[str(p/'probe.cu')],build_directory=str(b),
 extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','-lineinfo','-gencode','arch=compute_120,code=sm_120'],
 extra_ldflags=['-lcublas'],verbose=True)

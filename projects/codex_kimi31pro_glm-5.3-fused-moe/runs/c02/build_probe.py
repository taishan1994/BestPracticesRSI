import os
from pathlib import Path
from torch.utils.cpp_extension import load
root=Path(__file__).resolve().parents[2]
build=root/'runs/c02/build'
print(f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)
print(f'BUILD_SOURCE={root / "kernels/glm52_fused_moe/grouped_moe.cu"}',flush=True)
ext=load('glm52_grouped_api',sources=[str(root/'kernels/glm52_fused_moe/grouped_moe.cu')],build_directory=str(build),verbose=True,extra_ldflags=['-lcublas'])

"""R5 CUDA block shared CPUTensor with direct R0 key ownership and exact math."""
import hashlib,os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
struct Mask2 { unsigned long long lo,hi; };

__global__ void mean_kernel(const bf* k,float* mean,int S,int D,int H) {
  int block=blockIdx.x,head=blockIdx.z*H+blockIdx.y,d=threadIdx.x;
  if(d>=D)return;
  int nb=(S+63)/64,n=min(64,S-block*64);
  long off=(long)head*S*D;float sum=0.f;
  for(int j=0;j<n;++j)sum+=__bfloat162float(k[off+(long)(block*64+j)*D+d]);
  mean[((long)head*nb+block)*D+d]=sum/n;
}

__global__ __launch_bounds__(128) void new_kern_stub() {}
'''
# placeholder until a single clean implementation is validated.

"""Independent CUDA baseline for the public NSA problem.

Two 64-bit words identify selected blocks for every query; attention gathers
those keys plus the last-64 causal window in ascending key order. No archived
candidate code or other model trace was used.
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
struct Mask2 { unsigned long long lo, hi; };

__global__ void mean_kernel(const bf* k, float* mean, int S, int D, int H) {
  int block=blockIdx.x, head=blockIdx.z*H+blockIdx.y, d=threadIdx.x;
  if(d>=D)return;
  int nb=(S+63)/64,n=min(64,S-block*64);
  long off=(long)head*S*D;
  float sum=0;
  for(int j=0;j<n;++j)sum+=__bfloat162float(k[off+(long)(block*64+j)*D+d]);
  mean[((long)head*nb+block)*D+d]=sum/n;
}

__global__ __launch_bounds__(128) void pick_kernel(const bf* q,const bf* k,
    const float* mean,int S,int D,int H,Mask2* masks) {
  int h=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
  int nb=(S+63)/64;
  long off=((long)blockIdx.z*H+h)*S*D;
  long mio=(((long)blockIdx.z*H+h)*nb)*D;
  __shared__ float score[128];
  for(int b=tid;b<=t/64;b+=128) {
    float sum=0;
    if(b<t/64) {
      for(int d=0;d<D;++d)
        sum+=__bfloat162float(q[off+(long)t*D+d])*mean[mio+(long)b*D+d];
      score[b]=sum*rsqrtf((float)D);
    } else {
      for(int j=b*64;j<=t;++j)for(int d=0;d<D;++d)
        sum+=__bfloat162float(q[off+(long)t*D+d])*__bfloat162float(k[off+(long)j*D+d]);
      score[b]=sum*rsqrtf((float)D)/(t-b*64+1);
    }
  }
  __syncthreads();
  if(tid==0 && t/64<8 && t<512) {
    // There are fewer than eight eligible blocks: exact all-block mask.
    unsigned long long mask=(1ull<<(t/64+1))-1ull;
    masks[((long)blockIdx.z*H+h)*S+t]={mask,0ull};
  }
  if(tid==0 && t/64>=8) {
    int best[8];
    for(int z=0;z<8;++z)best[z]=-1;
    for(int b=0;b<=t/64;++b)for(int z=0;z<8;++z) {
      if(best[z]<0||score[b]>score[best[z]]||(score[b]==score[best[z]]&&b>best[z])) {
        for(int y=7;y>z;--y)best[y]=best[y-1];
        best[z]=b;
        break;
      }
    }
    Mask2 selected={0ull,0ull};
    for(int z=0;z<8;++z) {
      int b=best[z];
      if(b<0)continue;
      if(b<64)selected.lo|=1ull<<b;
      else selected.hi|=1ull<<(b-64);
    }
    masks[((long)blockIdx.z*H+h)*S+t]=selected;
  }
}

template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,
    bf* out,int S,int H) {
  int h=blockIdx.x,t=blockIdx.y,l=threadIdx.x;
  long off=((long)blockIdx.z*H+h)*S*D;
  constexpr int R=D/32;
  float qv[R],acc[R];
#pragma unroll
  for(int r=0;r<R;++r) {
    qv[r]=__bfloat162float(q[off+(long)t*D+r*32+l]);acc[r]=0;
  }
  Mask2 chosen=masks[((long)blockIdx.z*H+h)*S+t];
  float m=-INFINITY,denom=0;
  // Strictly increasing blocks, including current block with its causal tail.
  for(int b=0;b<=t/64;++b) {
    bool selected=(b<64?((chosen.lo>>b)&1ull):((chosen.hi>>(b-64))&1ull));
    if(!selected&&b<((t-63)/64))continue;
    int end=min(b*64+64,t+1);
    for(int j=b*64;j<end;++j) {
      // The second check is warp-uniform and acts exactly like reference
      // sorted-union extraction: no local key can be counted twice.
      selected=(b<64?((chosen.lo>>b)&1ull):((chosen.hi>>(b-64))&1ull));
      if(!selected&&j<=t-64)continue;
      float dot=0;
#pragma unroll
      for(int r=0;r<R;++r)dot+=qv[r]*__bfloat162float(k[off+(long)j*D+r*32+l]);
#pragma unroll
      for(int sh=16;sh>0;sh>>=1)dot+=__shfl_down_sync(0xffffffff,dot,sh);
      dot=__shfl_sync(0xffffffff,dot,0);
      float s=dot*rsqrtf((float)D),nm=fmaxf(m,s);
      float c=m==-INFINITY?0:expf(m-nm),e=expf(s-nm);
      denom=denom*c+e;
#pragma unroll
      for(int r=0;r<R;++r)
        acc[r]=acc[r]*c+e*__bfloat162float(v[off+(long)j*D+r*32+l]);
      m=nm;
    }
  }
#pragma unroll
  for(int r=0;r<R;++r)out[off+(long)t*D+r*32+l]=__float2bfloat16(acc[r]/denom);
}

torch::Tensor nsa(torch::Tensor q,torch::Tensor k,torch::Tensor v) {
  TORCH_CHECK(q.is_cuda()&&q.is_contiguous()&&q.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&k.scalar_type()==at::kBFloat16);
  TORCH_CHECK(v.is_cuda()&&v.is_contiguous()&&v.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes());
  int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3),nb=(S+63)/64;
  auto output=torch::empty_like(q);
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 mg(nb,H,B),pg(H,S,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  pick_kernel<<<pg,128,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    mean.data_ptr<float>(),S,D,H,(Mask2*)masks.data_ptr());
  if(D==64) attend_kernel<64><<<pg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)output.data_ptr(),S,H);
  else if(D==128) attend_kernel<128><<<pg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)output.data_ptr(),S,H);
  else TORCH_CHECK(false,"requires D=64 or 128");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("nsa",&nsa); }
"""
KEY=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD=Path(os.getenv("NSA_BUILD_DIR",str(Path.home()/".cache"/"nsa_rsi")))/KEY
BUILD.mkdir(parents=True, exist_ok=True)
EXT=load_inline(name="n"+KEY,cpp_sources="",cuda_sources=CUDA_SOURCE,
    build_directory=str(BUILD),
    extra_cuda_cflags=["-O3","-std=c++17","--use_fast_math","-gencode=arch=compute_120,code=sm_120"],
    verbose=os.getenv("NSA_VERBOSE","0")=="1")

class Model(torch.nn.Module):
    def __init__(self,B:int,H:int,S:int,D:int):
        super().__init__()
        self.B,self.H,self.S,self.D=B,H,S,D
        self.register_buffer("_dummy",torch.zeros(1,dtype=torch.bfloat16))
    def forward(self,q,k,v): return EXT.nsa(q,k,v)


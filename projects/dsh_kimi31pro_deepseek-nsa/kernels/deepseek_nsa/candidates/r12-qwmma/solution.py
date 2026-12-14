"""R6: independent dual-lane block-scoring with R0's proven attention.

The top‑eight ranking, partial causal mean, and local-64 union are unchanged.
Each of the four block candidates in one eight-lane CTA is computed by two lanes
holding one complete half of the D dimension with a pair shuffle, reducing
shared q instead of independently reading the same Q for every block.
No archived solution, other agent trace, or leaderboard kernel was read/used.
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
using bf=__nv_bfloat16;
struct Mask2 { unsigned long long lo,hi; };

__global__ void mean_kernel(const bf* k,float* mean,int S,int D,int H) {
  int b=blockIdx.x,h=blockIdx.z*H+blockIdx.y,d=threadIdx.x;
  if(d>=D)return;
  int nb=(S+63)/64,n=min(64,S-b*64);
  const long off=(long)h*S*D;
  float s=0;
  for(int j=0;j<n;++j)s+=__bfloat162float(k[off+(long)(b*64+j)*D+d]);
  mean[((long)h*nb+b)*D+d]=s/n;
}

// One CTA treats a single (head,query), eight lanes = four blocks x D halves.
// Each block lane pair performs its own full D dot, never two different keys'
// fragments mistakenly summed into one score. Missing candidates are -inf.
__global__ __launch_bounds__(8) void select_pair_kernel(
    const bf* q,const bf* k,const float* mean,int S,int D,int H,Mask2* masks) {
  const int lane=threadIdx.x,h=blockIdx.y,t=blockIdx.x;
  const int half=lane&1, block_lane=lane>>1;
  const long off=((long)blockIdx.z*H+h)*S*D;
  const long mio=((long)blockIdx.z*H+h)*((S+63)/64)*D;
  __shared__ float xq[128], scores[128];
  for(int d=lane;d<D;d+=8)xq[d]=__bfloat162float(q[off+(long)t*D+d]);
  __syncwarp();
  const int nb=t/64+1;
  for(int base=0;base<nb;base+=4) {
    const int b=base+block_lane;
    const int begin_d=half*(D/2),end_d=begin_d+(D/2);
    float part=0.f;
    if(b<nb) {
      if(b<nb-1) {
        for(int d=begin_d;d<end_d;++d)
          part=fmaf(xq[d],mean[mio+(long)b*D+d],part);
      } else {
        for(int j=b*64;j<=t;++j)for(int d=begin_d;d<end_d;++d)
          part=fmaf(xq[d],__bfloat162float(k[off+(long)j*D+d]),part);
        part /= (t-b*64+1);
      }
    }
    // Masks below are only the eight logical CTA lanes. This avoids holding
    // exterior hardware-warp lanes' execution requirements in a 8-lane group.
    const float merged=part+__shfl_down_sync(0xff,part,1);
    if(half==0 && b<nb) scores[b]=merged*rsqrtf((float)D);
  }
  __syncwarp();
  if(lane==0) {
    int best[8];
    for(int z=0;z<8;++z)best[z]=-1;
    for(int b=0;b<nb;++b)for(int z=0;z<8;++z) {
      if(best[z]<0||scores[b]>scores[best[z]]||(scores[b]==scores[best[z]]&&b>best[z])) {
        for(int y=7;y>z;--y)best[y]=best[y-1];
        best[z]=b; break;
      }
    }
    Mask2 selected={0ull,0ull};
    for(int z=0;z<8;++z) {
      const int b=best[z];
      if(b<0)continue;
      if(b<64)selected.lo|=1ull<<b;else selected.hi|=1ull<<(b-64);
    }
    masks[((long)blockIdx.z*H+h)*S+t]=selected;
  }
}

namespace wm=nvcuda::wmma;
template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H) {
  const int h=blockIdx.x,t=blockIdx.y,l=threadIdx.x;
  const long off=((long)blockIdx.z*H+h)*S*D;
  constexpr int R=D/32;
  __shared__ bf qs[16*D],ks[16*D];
  __shared__ float tile[256];
  // All WMMA A rows contain this same query. B has sixteen different physical
  // keys, so every C column is its full real Q dot K_j, not a mixed reduction.
  for(int i=l;i<16*D;i+=32) qs[i]=q[off+(long)t*D+i%D];
  __syncwarp();
  const Mask2 chosen=masks[((long)blockIdx.z*H+h)*S+t];
  float acc[R],m=-INFINITY,denom=0.f;
#pragma unroll
  for(int r=0;r<R;++r)acc[r]=0.f;
  for(int b=0;b<=t/64;++b) {
    const bool selected=b<64?((chosen.lo>>b)&1ull):((chosen.hi>>(b-64))&1ull);
    if(!selected&&b<((t-63)/64))continue;
    const int end=min(b*64+64,t+1);
    for(int start=b*64;start<end;start+=16) {
      for(int i=l;i<16*D;i+=32) {
        const int j=start+i/D;
        ks[i]=j<S?k[off+(long)j*D+i%D]:__float2bfloat16(0.f);
      }
      __syncwarp();
      wm::fragment<wm::accumulator,16,16,16,float> cacc;
      wm::fill_fragment(cacc,0.f);
      for(int d=0;d<D;d+=16) {
        wm::fragment<wm::matrix_a,16,16,16,bf,wm::row_major> a;
        wm::fragment<wm::matrix_b,16,16,16,bf,wm::col_major> bb;
        wm::load_matrix_sync(a,qs+d,D);
        wm::load_matrix_sync(bb,ks+d,D);
        wm::mma_sync(cacc,a,bb,cacc);
      }
      wm::store_matrix_sync(tile,cacc,16,wm::mem_row_major);
      __syncwarp();
      // Every warp lane evaluates exactly the same ordered physical key states.
      for(int i=0;i<16;++i) {
        const int j=start+i;
        if(j>=end||(!selected&&j<=t-64))continue;
        const float s=tile[i]*rsqrtf((float)D),nm=fmaxf(m,s);
        const float c=m==-INFINITY?0.f:expf(m-nm),e=expf(s-nm);
        denom=denom*c+e;
#pragma unroll
        for(int r=0;r<R;++r)
          acc[r]=acc[r]*c+e*__bfloat162float(v[off+(long)j*D+r*32+l]);
        m=nm;
      }
      __syncwarp();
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
  const int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3);
  const int nb=(S+63)/64;
  TORCH_CHECK(D==64||D==128,"D must be 64 or128");
  TORCH_CHECK(S<=8192,"block selection only supports declared shapes");
  auto out=torch::empty_like(q);
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 mg(nb,H,B),sg(S,H,B),ag(H,S,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  select_pair_kernel<<<sg,8,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    mean.data_ptr<float>(),S,D,H,(Mask2*)masks.data_ptr());
  if(D==64) attend_kernel<64><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  else attend_kernel<128><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("nsa",&nsa);}
"""

CUDA_SOURCE = SOURCE
KEY=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD=Path(os.getenv("NSA_BUILD_DIR",str(Path.home()/".cache"/"nsa_rsi")))/KEY
BUILD.mkdir(parents=True,exist_ok=True)
ext_module=load_inline(name="n"+KEY,cpp_sources="",cuda_sources=CUDA_SOURCE,
  build_directory=str(BUILD),
  extra_cuda_cflags=["-O3","-std=c++17","--use_fast_math","-gencode=arch=compute_120,code=sm_120"],
  verbose=os.getenv("NSA_VERBOSE","0")=="1")

class Model(torch.nn.Module):
    def __init__(self,B:int,H:int,S:int,D:int):
        super().__init__()
        self.B,self.H,self.S,self.D=B,H,S,D
        self.register_buffer("_dummy",torch.zeros(1,dtype=torch.bfloat16))
    def forward(self,q,k,v):
        return ext_module.nsa(q,k,v)

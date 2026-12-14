"""Own CUDA tiled-selected-attention variant, public NSA problem only."""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
struct Mask2 {unsigned long long lo,hi;};

__global__ void mean_kernel(const bf* k,float* mean,int S,int D,int H) {
  int block=blockIdx.x,head=blockIdx.z*H+blockIdx.y,d=threadIdx.x;
  if(d>=D)return;
  int nb=(S+63)/64,n=min(64,S-block*64);
  long off=(long)head*S*D;float sum=0.f;
  for(int j=0;j<n;++j)sum+=__bfloat162float(k[off+(long)(block*64+j)*D+d]);
  mean[((long)head*nb+block)*D+d]=sum/n;
}

__global__ __launch_bounds__(128) void pick_kernel(
 const bf* q,const bf* k,const float* mean,int S,int D,int H,Mask2* masks) {
  int h=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
  long off=((long)blockIdx.z*H+h)*S*D;
  long mio=(((long)blockIdx.z*H+h)*((S+63)/64))*D;
  __shared__ float scores[128];
  for(int b=tid;b<=t/64;b+=128) {
    float sum=0.f;
    if(b<t/64) {
      for(int d=0;d<D;++d)
        sum+=__bfloat162float(q[off+(long)t*D+d])*mean[mio+(long)b*D+d];
      scores[b]=sum*rsqrtf((float)D);
    }else{
      for(int j=b*64;j<=t;++j)
        for(int d=0;d<D;++d)
          sum+=__bfloat162float(q[off+(long)t*D+d])*__bfloat162float(k[off+(long)j*D+d]);
      scores[b]=sum*rsqrtf((float)D)/(t-b*64+1);
    }
  }
  __syncthreads();
  if(tid==0) {
    int best[8];
    for(int z=0;z<8;++z)best[z]=-1;
    for(int b=0;b<=t/64;++b)for(int z=0;z<8;++z) {
      if(best[z]<0||scores[b]>scores[best[z]]||
          (scores[b]==scores[best[z]]&&b>best[z])) {
        for(int y=7;y>z;--y)best[y]=best[y-1];
        best[z]=b;break;
      }
    }
    Mask2 selected={0ull,0ull};
    for(int z=0;z<8;++z) {
      int b=best[z];
      if(b>=0&&b<64)selected.lo|=1ull<<b;
      else if(b>=64)selected.hi|=1ull<<(b-64);
    }
    masks[((long)blockIdx.z*H+h)*S+t]=selected;
  }
}

// Each lane owns key j=l modulo32 in a 32-key tile, and its original R
// V-channel positions. The tile max is common to whole 32-key tile (thus all
// lane states keep one scalar tile stream). Across tiles, online-softmax state
// is rebased once. Final independent 32-key-strided streams are merged with
// actual per-lane state max; no score-to-frame or uninitialized output occurs.
template<int D> __global__ __launch_bounds__(32) void attend_kernel(
 const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H) {
  int h=blockIdx.x,t=blockIdx.y,lane=threadIdx.x;
  long off=((long)blockIdx.z*H+h)*S*D;
  constexpr int R=D/32;
  float qv[R],acc[R];
#pragma unroll
  for(int r=0;r<R;++r) {
    qv[r]=__bfloat162float(q[off+(long)t*D+r*32+lane]);acc[r]=0.f;
  }
  Mask2 mask=masks[((long)blockIdx.z*H+h)*S+t];
  float mm=-INFINITY,denom=0.f;
  int end=max(0,t-63);
  for(int begin=0;begin<t;begin+=32) {
    int key=begin+lane;
    bool selected = false;
    if(key<=t) {
      int block=key/64;
      selected = block<64 ? ((mask.lo>>block)&1ull) : ((mask.hi>>(block-64))&1ull);
    }
    bool take=selected||key>=end;
    float dot=0.f;
    if(take) {
#pragma unroll
      for(int r=0;r<R;++r)
        dot+=qv[r]*__bfloat162float(k[off+(long)key*D+r*32+lane]);
    }
#pragma unroll
    for(int sh=16;sh>0;sh>>=1)dot+=__shfl_down_sync(0xffffffff,dot,sh);
    dot=__shfl_sync(0xffffffff,dot,0);
    float score=take?dot*rsqrtf((float)D):-INFINITY;
    float tile_max=score;
    for(int sh=16;sh>0;sh>>=1)tile_max=fmaxf(tile_max,__shfl_down_sync(0xffffffff,tile_max,sh));
    float next=fmaxf(mm,tile_max);
    float corr=mm==-INFINITY?0.f:expf(mm-next);
    float weight=take?expf(score-next):0.f;
    denom=denom*corr+weight;
#pragma unroll
    for(int r=0;r<R;++r)
      acc[r]=acc[r]*corr+weight*(take?__bfloat162float(v[off+(long)key*D+r*32+lane]):0.f);
    mm=next;
  }
  // Tree log-sum-exp merges fixed disjoint 32-key-strided streams. Each stream
  // has at most ceil(selected_count/32) items, not one item per lane.
#pragma unroll
  for(int sh=16;sh>0;sh>>=1) {
    float other_m=__shfl_down_sync(0xffffffff,mm,sh);
    float other_l=__shfl_down_sync(0xffffffff,denom,sh);
    float nm=fmaxf(mm,other_m);
    float lc=mm==-INFINITY?0.f:expf(mm-nm);
    float oc=other_m==-INFINITY?0.f:expf(other_m-nm);
    denom=denom*lc+other_l*oc;
#pragma unroll
    for(int r=0;r<R;++r)
      acc[r]=acc[r]*lc+__shfl_down_sync(0xffffffff,acc[r],sh)*oc;
    mm=nm;
  }
  float merged_l=__shfl_sync(0xffffffff,denom,0);
#pragma unroll
  for(int r=0;r<R;++r) {
    float a=__shfl_sync(0xffffffff,acc[r],0);
    out[off+(long)t*D+r*32+lane]=__float2bfloat16(a/merged_l);
  }
}

torch::Tensor nsa(torch::Tensor q,torch::Tensor k,torch::Tensor v) {
  TORCH_CHECK(q.is_cuda()&&q.is_contiguous()&&q.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&k.scalar_type()==at::kBFloat16);
  TORCH_CHECK(v.is_cuda()&&v.is_contiguous()&&v.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes());
  int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3),nb=(S+63)/64;
  auto out=torch::empty_like(q);
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 mg(nb,H,B),pg(H,S,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  pick_kernel<<<pg,128,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
      mean.data_ptr<float>(),S,D,H,(Mask2*)masks.data_ptr());
  if(D==64)attend_kernel<64><<<pg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  else if(D==128)attend_kernel<128><<<pg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  else TORCH_CHECK(false,"D must be 64 or128");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("nsa",&nsa); }
"""
KEY=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD=Path(os.getenv("NSA_BUILD_DIR",str(Path.home()/".cache"/"nsa_rsi")))/KEY
BUILD.mkdir(parents=True,exist_ok=True)
EXT=load_inline(name="n"+KEY,cpp_sources="",cuda_sources=CUDA_SOURCE,
  build_directory=str(BUILD),extra_cuda_cflags=["-O3","-std=c++17","--use_fast_math","-gencode=arch=compute_120,code=sm_120"],
  verbose=os.getenv("NSA_VERBOSE","0")=="1")

class Model(torch.nn.Module):
  def __init__(self,B:int,H:int,S:int,D:int):
    super().__init__();self.B,self.H,self.S,self.D=B,H,S,D
    self.register_buffer("_dummy",torch.zeros(1,dtype=torch.bfloat16))
  def forward(self,q,k,v):return EXT.nsa(q,k,v)

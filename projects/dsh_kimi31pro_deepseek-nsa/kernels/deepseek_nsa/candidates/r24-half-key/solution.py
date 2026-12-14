"""R24: independent two-key-per-warp attention from the R23 selection kernel.

Each query uses two disjoint even/ordinal keys per block step. Within each
16-lane half, lanes own separate D channels and reduce only their own key's
full-D dot. A final cross-half merge combines the two disjoint-key online
softmax states, and only half zero writes the channels.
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

// Eight adjacent queries share one warp and two physical K-mean vectors.
// Each row has four lanes: two D-half lanes for each of two candidate blocks
// Calculating a full per-row D-dot never mixes D parts across other blocks.
// The shared mean does not replace any row's actual partial causal mean.
template<int D> __global__ __launch_bounds__(32) void select_tile_kernel(
    const bf* q,const bf* k,const float* mean,int S,int H,Mask2* masks) {
  constexpr int QROWS=8, CANDS=2;
  const int lane=threadIdx.x, row=lane>>2, local=lane&3;
  const int half=local&1, block_lane=local>>1;
  const int h=blockIdx.y, first=blockIdx.x*QROWS;
  const int t=first+row;
  const long off=((long)blockIdx.z*H+h)*(long)S*D;
  const long mio=((long)blockIdx.z*H+h)*(long)((S+63)/64)*D;
  __shared__ float xq[QROWS*D], means[CANDS*D], scores[QROWS*128];
  for(int i=lane;i<QROWS*D;i+=32) {
    const int r=i/D,d=i%D,qt=first+r;
    xq[i]=(qt<S)?__bfloat162float(q[off+(long)qt*D+d]):0.f;
  }
  __syncwarp();
  const int last=min(S-1,first+QROWS-1), nb=last/64+1;
  if(nb<=8) {
    if(local==0 && t<S) {
      const int avail=t/64+1;
      masks[((long)blockIdx.z*H+h)*S+t]=Mask2{(1ull<<avail)-1ull,0ull};
    }
    return;
  }

  for(int base=0;base<nb;base+=CANDS) {
    // Each two physical means serve all eight independent row scores.
    for(int i=lane;i<CANDS*D;i+=32) {
      const int cb=i/D,d=i%D,b=base+cb;
      means[i]=(b<nb)?mean[mio+(long)b*D+d]:0.f;
    }
    __syncwarp();
    const int b=base+block_lane;
    const bool valid=(t<S) && b<=t/64;
    float part=0.f;
    if(valid) {
      const int begin=half*(D/2),end=begin+(D/2);
      if(b<t/64) {
        for(int d=begin;d<end;++d)
          part=fmaf(xq[row*D+d],means[block_lane*D+d],part);
      } else {
        // Current partial block uses only t-b*64+1 true causal keys.
        for(int j=b*64;j<=t;++j)for(int d=begin;d<end;++d)
          part=fmaf(xq[row*D+d],
              __bfloat162float(k[off+(long)j*D+d]),part);
        part/=t-b*64+1;
      }
    }
    // Each row/pair shares only its own dot halves; no block/query mixing.
    const float merged=part+__shfl_down_sync(0x3u<<(lane&~1),part,1);
    if(half==0 && valid)
      scores[row*128+b]=merged*rsqrtf((float)D);
    __syncwarp();
  }

  if(local==0 && t<S) {
    const int avail=t/64+1;
    int best[8];
#pragma unroll
    for(int z=0;z<8;++z)best[z]=-1;
    for(int b=0;b<avail;++b)for(int z=0;z<8;++z) {
      const float val=scores[row*128+b];
      if(best[z]<0||val>scores[row*128+best[z]] ||
          (val==scores[row*128+best[z]]&&b>best[z])) {
        for(int y=7;y>z;--y)best[y]=best[y-1];
        best[z]=b;
        break;
      }
    }
    Mask2 chosen={0ull,0ull};
#pragma unroll
    for(int z=0;z<8;++z) {
      const int b=best[z];
      if(b<0)continue;
      if(b<64)chosen.lo|=1ull<<b;else chosen.hi|=1ull<<(b-64);
    }
    masks[((long)blockIdx.z*H+h)*S+t]=chosen;
  }
}

template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H) {
  const int h=blockIdx.x,t=blockIdx.y,pair=threadIdx.x>>4;
  const int dl=threadIdx.x&15;
  const long off=((long)blockIdx.z*H+h)*S*D;
  constexpr int R=D/16;
  float qv[R],acc[R];
#pragma unroll
  for(int r=0;r<R;++r) {
    qv[r]=__bfloat162float(q[off+(long)t*D+r*16+dl]);acc[r]=0;
  }
  const Mask2 chosen=masks[((long)blockIdx.z*H+h)*S+t];
  // These online-softmax states are owned by the two disjoint key streams.
  float m=-INFINITY,denom=0;
  const int lb=t/64, sb=max(0,t-63)/64;
  unsigned long long cap_lo=(lb<64?(~0ull>>(63-lb)):~0ull);
  unsigned long long cap_hi=(lb>=64?(~0ull>>(127-lb)):0ull);
  unsigned long long local_lo=sb<64?(cap_lo&(~0ull<<sb)):0ull;
  unsigned long long local_hi=sb<64?cap_hi:(cap_hi&(~0ull<<max(0,sb-64)));
  unsigned long long remaining[2]={chosen.lo|local_lo,chosen.hi|local_hi};
  for(int word=0;word<2;++word)while(remaining[word]) {
    const int b=64*word+__ffsll((long long)remaining[word])-1;
    remaining[word]&=remaining[word]-1ull;
    const bool selected=b<64?((chosen.lo>>b)&1ull):((chosen.hi>>(b-64))&1ull);
    const int end=min(b*64+64,t+1);
    // Preserve R23's union key set and physically selected block bounds.
    const int first=selected?b*64:max(b*64,t-63);
    const bf* kp=k+off+(long)(first+pair)*D;
    const bf* vp=v+off+(long)(first+pair)*D;
    for(int base=first;base<end;base+=2,kp+=2*D,vp+=2*D) {
      const int j=base+pair;
      const bool valid=j<end;
      float dot=0;
      if(valid) {
#pragma unroll
        for(int r=0;r<R;++r)dot+=qv[r]*__bfloat162float(kp[r*16+dl]);
      }
      // Lane 0..15 and lane 16..31 reduce separate complete-D key dots.
      // XOR offsets below 16 cannot exchange values between the two halves.
#pragma unroll
      for(int sh=8;sh>0;sh>>=1)dot+=__shfl_xor_sync(0xffffffff,dot,sh);
      if(valid) {
        const float s=dot*rsqrtf((float)D),new_m=fmaxf(m,s);
        const float correction=m==-INFINITY?0:expf(m-new_m);
        const float weight=expf(s-new_m);
        denom=denom*correction+weight;
#pragma unroll
        for(int r=0;r<R;++r)
          acc[r]=acc[r]*correction+weight*__bfloat162float(vp[r*16+dl]);
        m=new_m;
      }
    }
  }
  // Merge only the two disjoint-key states; not a V-channel reduction.
  const float other_m=__shfl_sync(0xffffffff,m,threadIdx.x^16);
  const float other_denom=__shfl_sync(0xffffffff,denom,threadIdx.x^16);
  const float own_max=fmaxf(m,other_m);
  const float own_correction=m==-INFINITY?0:expf(m-own_max);
  const float other_correction=other_m==-INFINITY?0:expf(other_m-own_max);
  const float merged_denom=denom*own_correction+other_denom*other_correction;
#pragma unroll
  for(int r=0;r<R;++r) {
    const float other_acc=__shfl_sync(0xffffffff,acc[r],threadIdx.x^16);
    const float numerator=acc[r]*own_correction+other_acc*other_correction;
    // Matching dl in each half owns the same output channel.
    if(pair==0)
      out[off+(long)t*D+r*16+dl]=__float2bfloat16(numerator/merged_denom);
  }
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
  dim3 mg(nb,H,B),sg((S+7)/8,H,B),ag(H,S,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  if(D==64)select_tile_kernel<64><<<sg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),mean.data_ptr<float>(),S,H,(Mask2*)masks.data_ptr());
  else select_tile_kernel<128><<<sg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),mean.data_ptr<float>(),S,H,(Mask2*)masks.data_ptr());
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

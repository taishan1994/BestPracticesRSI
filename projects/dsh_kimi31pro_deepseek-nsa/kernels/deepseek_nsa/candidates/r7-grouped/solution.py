"""R7 corrective candidate: measured R6 mean/selection, R0 warp attention.

The defective grouped-subgroup attention has been removed. One query occupies
one whole physical warp: all lanes cover fresh, nonoverlapping D/32 point
products per key, then perform R0's full warp shuffle reduction. A shared max
and denominator apply the same FP32 online-softmax update across every D
component. This preserves selected/local causal union, FP32 logits/value
accumulation and warp-common per-key states without multigroup
shared score tables. R6 selection arithmetic/control and class binding remain.
Only static AST/logic tests have been run during the ongoing R6 check; no CUDA
compile or GPU runtime/performance claim is made.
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

// Preserve R6 selector arithmetic and control flow. In fixed-size rank chunks,
// all eight CTA lanes take the same shuffle, even for zero-filled invalid pairs.
__global__ void mean_kernel(const bf* k,float* mean,int S,int D,int H) {
  int b=blockIdx.x,h=blockIdx.z*H+blockIdx.y,d=threadIdx.x;
  if(d>=D)return;
  int nb=(S+63)/64,n=min(64,S-b*64);
  const long off=(long)h*S*D;
  float s=0;
  for(int j=0;j<n;++j)s+=__bfloat162float(k[off+(long)(b*64+j)*D+d]);
  mean[(long long)(h*nb+b)*D+d]=s/n;
}

__global__ __launch_bounds__(8) void select_pair_kernel(
    const bf* q,const bf* k,const float* mean,int S,int D,int H,Mask2* masks) {
  const int lane=threadIdx.x,h=blockIdx.y,t=blockIdx.x;
  const int half=lane&1, block_lane=lane>>1;
  const long long off=(long long)(blockIdx.z*H+h)*S*D;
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
    // Mask covers exactly this 8-lane CTA: each sibling arrives together.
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
// End R6 selector kernel source.

template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,
    bf* out,int S,int H) {
  const int h=blockIdx.x,t=blockIdx.y,lane=threadIdx.x;
  const long long off=(long long)(blockIdx.z*H+h)*S*D;
  constexpr int R=D/32;
  float qv[R],acc[R];
#pragma unroll
  for(int r=0;r<R;++r) {
    qv[r]=__bfloat162float(q[off+(long long)t*D+r*32+lane]);
    acc[r]=0.f;
  }
  const Mask2 chosen=masks[(long long)(blockIdx.z*H+h)*S+t];
  float m=-INFINITY,denom=0.f;
  // Identical per-key R0 semantics for both selected and causal-local keys.
  // All 32 lanes compute D/32 independent spatial channel products, reduce
  // their one-key dot, then retain one common FP32 m/denom per lane state.
  for(int b=0;b<=t/64;++b) {
    const bool selected=b<64?((chosen.lo>>b)&1ull):((chosen.hi>>(b-64))&1ull);
    if(!selected&&b<((t-63)/64))continue;
    const int end=min(b*64+64,t+1);
    for(int j=b*64;j<end;++j) {
      if(!selected&&j<=t-64)continue;
      float dot=0.f;
#pragma unroll
      for(int r=0;r<R;++r)dot+=qv[r]*__bfloat162float(k[off+(long long)j*D+r*32+lane]);
#pragma unroll
      for(int sh=16;sh>0;sh>>=1)dot+=__shfl_down_sync(0xffffffff,dot,sh);
      dot=__shfl_sync(0xffffffff,dot,0);
      const float s=dot*rsqrtf((float)D),nm=fmaxf(m,s);
      const float c=m==-INFINITY?0.f:expf(m-nm),e=expf(s-nm);
      denom=denom*c+e;
#pragma unroll
      for(int r=0;r<R;++r)
        acc[r]=acc[r]*c+e*__bfloat162float(v[off+(long long)j*D+r*32+lane]);
      m=nm;
    }
  }
#pragma unroll
  for(int r=0;r<R;++r)
    out[off+(long long)t*D+r*32+lane]=__float2bfloat16(acc[r]/denom);
}

torch::Tensor nsa(torch::Tensor q,torch::Tensor k,torch::Tensor v) {
  TORCH_CHECK(q.dim()==4,"q must be [B,H,S,D]");
  TORCH_CHECK(q.is_cuda()&&q.is_contiguous()&&q.scalar_type()==at::kBFloat16,
      "q must be contiguous CUDA BF16");
  TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&k.scalar_type()==at::kBFloat16,
      "k must be contiguous CUDA BF16");
  TORCH_CHECK(v.is_cuda()&&v.is_contiguous()&&v.scalar_type()==at::kBFloat16,
      "v must be contiguous CUDA BF16");
  TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes(),
      "q, k and v must have identical shapes");
  const int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3);
  TORCH_CHECK(B>0&&H>0&&S>0,"B, H and S must be positive");
  TORCH_CHECK(D==64||D==128,"D must be 64 or 128");
  TORCH_CHECK(S<=8192,"selection mask supports S<=8192");
  const int nb=(S+63)/64;
  auto out=torch::empty_like(q);
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto stream=at::cuda::getCurrentCUDAStream();

  dim3 mg(nb,H,B),sg(S,H,B),ag(H,S,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  select_pair_kernel<<<sg,8,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    mean.data_ptr<float>(),S,D,H,(Mask2*)masks.data_ptr());
  if(D==64) attend_kernel<64><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),
    (const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  else attend_kernel<128><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),(const bf*)v.data_ptr(),
    (const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("nsa",&nsa);}
"""

CUDA_SOURCE = SOURCE
KEY = hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD = Path(os.getenv("NSA_BUILD_DIR", str(Path.home()/".cache"/"nsa_rsi")))/KEY
BUILD.mkdir(parents=True, exist_ok=True)
ext_module = load_inline(name="n"+KEY, cpp_sources="", cuda_sources=CUDA_SOURCE,
    build_directory=str(BUILD),
    extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math",
        "-gencode=arch=compute_120,code=sm_120"],
    verbose=os.getenv("NSA_VERBOSE", "0") == "1")

class Model(torch.nn.Module):
    def __init__(self, B:int, H:int, S:int, D:int):
        super().__init__()
        self.B, self.H, self.S, self.D = B, H, S, D
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, q, k, v):
        return ext_module.nsa(q, k, v)

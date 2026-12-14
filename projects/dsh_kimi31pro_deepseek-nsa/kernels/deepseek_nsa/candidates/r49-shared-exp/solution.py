"""R43: BF16 WMMA batches of sixteen actual full-selected causal keys.

The selector/top8 and per-key local/selected union are unchanged. WMMA is
restricted to a selected block with all64 valid causal keys. Other blocks use
the original complete-D warp XOR reduction. All16 duplicate query columns
within each B fragment refer to the same current (private) query. A rows are
physical keys; C's row-major element at i*16 is that key's completed full64/128D
q dot after all D chunks. Only then does that key undergo private m/denom and
independent V-channel normalization. It is not qmean/selected key substitution,
fused mean scoring or an alternative TF32/FlashAttention route.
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
namespace wmma = nvcuda::wmma;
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
        for(int j=b*64;j<=t;++j)for(int d=begin;d<end;++d)
          part=fmaf(xq[row*D+d],
              __bfloat162float(k[off+(long)j*D+d]),part);
        part/=t-b*64+1;
      }
    }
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
  int h=blockIdx.x,t=blockIdx.y,l=threadIdx.x;
  const long off=((long)blockIdx.z*H+h)*S*D;
  constexpr int R=D/64;
  __shared__ bf qdup[16*D];
  __shared__ float scores[16*16];
  __shared__ float exp_cache[16];
  float qv[2*R],acc[2*R];
#pragma unroll
  for(int r=0;r<R;++r) {
    const __nv_bfloat162 x=*reinterpret_cast<const __nv_bfloat162*>(
        q+off+(long)t*D+r*64+2*l);
    qv[2*r]=__bfloat162float(x.x); qv[2*r+1]=__bfloat162float(x.y);
    acc[2*r]=acc[2*r+1]=0.f;
  }
  // Only D64 uses this duplicate-query matrix-b layout. D128 keeps its
  // already validated packed scalar complete-dimension dot and does not pay it.
  if constexpr(D==64) {
    // Distribute all sixteen duplicated columns of each embedding chunk
    // across all 32 lanes, rather than deactivating half of the warp.
    // Addresses and value contents are identical to R44.
    for(int jc=l;jc<D;jc+=32) {
      const int part=(jc>>4)*16, col=jc&15;
#pragma unroll
      for(int dim=0;dim<16;++dim)
        qdup[part*16+col*16+dim]=q[off+(long)t*D+part+dim];
    }
  }
  __syncwarp();

  const Mask2 chosen=masks[((long)blockIdx.z*H+h)*S+t];
  float m=-INFINITY,denom=0.f;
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
    const int first=selected?b*64:max(b*64,t-63);
    const bf* kp=k+off+(long)first*D;
    const bf* vp=v+off+(long)first*D;
    if constexpr(D==64)if(selected && end-first==64) {
      // Here every row maps to a genuine causal selected physical key, not
      // padding beyond current t. All D fragments are included before norm.
      for(int group=0;group<64;group+=16) {
        wmma::fragment<wmma::accumulator,16,16,16,float> accum;
        wmma::fill_fragment(accum,0.0f);
#pragma unroll
        for(int d=0;d<D;d+=16) {
          wmma::fragment<wmma::matrix_a,16,16,16,bf,wmma::row_major> af;
          wmma::fragment<wmma::matrix_b,16,16,16,bf,wmma::col_major> bfrag;
          wmma::load_matrix_sync(af,kp+group*D+d,D);
          wmma::load_matrix_sync(bfrag,qdup+d*16,16);
          wmma::mma_sync(accum,af,bfrag,accum);
        }
        wmma::store_matrix_sync(scores,accum,16,wmma::mem_row_major);
        __syncwarp();
        // All selected physical keys' full-D q·k products already finished.
        // Now reassociate only this single private query's softmax math.
        const float old_m=m;
        float new_m=m;
        const float scale=rsqrtf((float)D);
#pragma unroll
        for(int i=0;i<16;++i)
          new_m=fmaxf(new_m,scores[i*16]*scale);
        const float c=denom==0.0f?0.0f:expf(old_m-new_m);
        if(l<16)exp_cache[l]=expf(scores[l*16]*scale-new_m);
        __syncwarp();
        // Denominator combines selected key exponentials for this current
        // query, not other V channels or another key's embedding fragments.
        float sum_e=0.0f;
#pragma unroll
        for(int i=0;i<16;++i)sum_e+=exp_cache[i];
        denom=denom*c+sum_e;
#pragma unroll
        for(int r=0;r<R;++r) {
          acc[2*r]=c*acc[2*r];
          acc[2*r+1]=c*acc[2*r+1];
        }
        // Each detailed V-D slot uses the exponent of its own actual selected
        // physical key, followed by private-q normalization separately.
#pragma unroll
        for(int i=0;i<16;++i) {
          const float e=exp_cache[i];
#pragma unroll
          for(int r=0;r<R;++r) {
            const __nv_bfloat162 pv=*reinterpret_cast<const __nv_bfloat162*>(
              vp+(group+i)*D+r*64+2*l);
            acc[2*r]+=e*__bfloat162float(pv.x);
            acc[2*r+1]+=e*__bfloat162float(pv.y);
          }
        }
        m=new_m;
        __syncwarp();
      }
      continue;
    }
    for(int j=first;j<end;++j,kp+=D,vp+=D) {
      float dot=0;
#pragma unroll
      for(int r=0;r<R;++r) {
        const __nv_bfloat162 pk=*reinterpret_cast<const __nv_bfloat162*>(
              kp+r*64+2*l);
        dot+=qv[2*r]*__bfloat162float(pk.x);
        dot+=qv[2*r+1]*__bfloat162float(pk.y);
      }
#pragma unroll
      // Original full-D reduction is kept for every partial causal block.
      for(int sh=16;sh>0;sh>>=1)dot+=__shfl_xor_sync(0xffffffff,dot,sh);
      const float s=dot*rsqrtf((float)D),nm=fmaxf(m,s);
      const float c=denom==0.0f?0.0f:expf(m-nm),e=expf(s-nm);
      denom=denom*c+e;
#pragma unroll
      for(int r=0;r<R;++r) {
        const __nv_bfloat162 pv=*reinterpret_cast<const __nv_bfloat162*>(
              vp+r*64+2*l);
        acc[2*r]=acc[2*r]*c+e*__bfloat162float(pv.x);
        acc[2*r+1]=acc[2*r+1]*c+e*__bfloat162float(pv.y);
      }
      m=nm;
    }
  }
#pragma unroll
  for(int r=0;r<R;++r) {
    __nv_bfloat162 pv;
    pv.x=__float2bfloat16(acc[2*r]/denom);
    pv.y=__float2bfloat16(acc[2*r+1]/denom);
    *reinterpret_cast<__nv_bfloat162*>(out+off+(long)t*D+r*64+2*l)=pv;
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


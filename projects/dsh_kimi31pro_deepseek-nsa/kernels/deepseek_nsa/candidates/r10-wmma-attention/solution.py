"""R10 exact physical selection + BF16 WMMA query/key layered attention.

Original proven R6 FP32 block means and top-eight select are embedded unchanged.
Independent new implementation multiplies sixteen queries by sixteen real keys
for ALL D lanes with WMMA/FP32 accumulators.  No selected key is dropped or
merged into another key, and each V output dimension is accumulated separately.
Unmeasured candidate; no other person's solution or trace was read or adapted.
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

_CUDA_MEAN_SELECT = r'''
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
        best[z]=b;break;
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
'''

_CUDA_ATTENTION = r'''
namespace wm = nvcuda::wmma;
constexpr int ROWS=16;
constexpr int MAXK=576;

// Each warp owns sixteen queries. Each k tile is the physical sixteen keys,
// stored [key][D] into a BF16 matrix. C = QK^T uses every D channel before the
// independently assigned row*MAXK+rankblock*64+keyOffset storage is touched.
// Unlike invalid early layouts, score positions relate to physical K identity,
// not D components, and only a valid key ID participates in V accumulation.
template<int D> __global__ __launch_bounds__(32) void attend_wmma(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H) {
  const int lane=threadIdx.x;
  const int h=blockIdx.y,first=blockIdx.x*16;
  const long off=((long)blockIdx.z*H+h)*(long)S*D;
  const long moff=((long)blockIdx.z*H+h)*(long)S;
  constexpr int Q_BYTES=ROWS*D*sizeof(bf);
  constexpr int TILE_BYTES=ROWS*ROWS*D*sizeof(bf)/16;
  extern __shared__ unsigned char raw[];
  bf* qs=reinterpret_cast<bf*>(raw);
  bf* kt=qs+ROWS*D;
  float* scores=reinterpret_cast<float*>(kt+ROWS*D);
  short* ids=reinterpret_cast<short*>(scores+ROWS*MAXK);
  float* tile=reinterpret_cast<float*>(ids+ROWS*MAXK);
  float* rowmax=tile+ROWS*ROWS;
  float* denom=rowmax+ROWS;
  __shared__ Mask2 chosen[ROWS];
  for(int r=lane;r<ROWS;r+=32) {
    const int t=first+r;
    chosen[r]=t<S?masks[moff+t]:Mask2{0ull,0ull};
  }
  if(lane<ROWS) {
    chosen[lane]=first+lane<S?masks[moff+first+lane]:Mask2{0ull,0ull};
    rowmax[lane]=-INFINITY;
    denom[lane]=0.f;
  }
  for(int i=lane;i<ROWS*D;i+=32) {
    const int r=i/D,d=i%D,t=first+r;
    qs[i]=t<S?q[off+(long)t*D+d]:__float2bfloat16(0.f);
  }
  for(int i=lane;i<ROWS*MAXK;i+=32)ids[i]=-1;
  __syncwarp();

  const int last_t=min(S-1,first+ROWS-1);
  for(int b=0;b<=last_t/64;++b) {
    bool needed=false;
    for(int r=0;r<ROWS;++r) {
      const int t=first+r;
      bool selected=t<S&&(b<64?((chosen[r].lo>>b)&1ull):((chosen[r].hi>>(b-64))&1ull));
      needed |= (selected || ((t>=0 && b*64<=t && b*64+63>=max(0,t-63))));
    }
    if(!needed)continue;
    for(int nt=0;nt<4;++nt) {
      for(int i=lane;i<ROWS*D;i+=32) {
        const int d=i%D,key_local=i/D,j=b*64+nt*16+key_local;
        kt[i]=j<S?k[off+(long)j*D+d]:__float2bfloat16(0.f);
      }
      __syncwarp();
      wm::fragment<wm::accumulator,16,16,16,float> acc;
      wm::fill_fragment(acc,0.f);
      for(int d0=0;d0<D;d0+=16) {
        wm::fragment<wm::matrix_a,16,16,16,bf,wm::row_major> a;
        wm::fragment<wm::matrix_b,16,16,16,bf,wm::col_major> bb;
        wm::load_matrix_sync(a,qs+d0,D);
        wm::load_matrix_sync(bb,kt+d0,D);
        wm::mma_sync(acc,a,bb,acc);
      }
      wm::store_matrix_sync(tile,acc,16,wm::mem_row_major);
      __syncwarp();
      for(int i=lane;i<ROWS*16;i+=32) {
        const int r=i/16,o=i%16,t=first+r,j=b*64+nt*16+o;
        if(t>=S||j>t)continue;
        const bool selected=b<64?((chosen[r].lo>>b)&1ull):((chosen[r].hi>>(b-64))&1ull);
        if(!selected&&j<=t-64)continue;
        const int base=b<64?__popcll(chosen[r].lo&((1ull<<min(b,63))-1ull)):
          __popcll(chosen[r].lo)+__popcll(chosen[r].hi&((1ull<<(b-64))-1ull));
        const int slot=r*MAXK+base*64+nt*16+o;
        scores[slot]=tile[i]*rsqrtf((float)D);
        ids[slot]=(short)j;
      }
      __syncwarp();
    }
  }

  if(lane<ROWS&&first+lane<S) {
    const int base=lane*MAXK;
    float m=-INFINITY,de=0.f;
    for(int s=0;s<MAXK;++s)if(ids[base+s]>=0)m=fmaxf(m,scores[base+s]);
    for(int s=0;s<MAXK;++s)if(ids[base+s]>=0)de+=expf(scores[base+s]-m);
    rowmax[lane]=m;
    denom[lane]=de;
  }
  __syncwarp();
  constexpr int CH=D/32;
  for(int r=0;r<ROWS;++r) {
    const int t=first+r;
    if(t>=S)continue;
    float acc[CH];
#pragma unroll
    for(int c=0;c<CH;++c)acc[c]=0.f;
    const int base=r*MAXK;
    for(int s=0;s<MAXK;++s) {
      const int j=ids[base+s];
      if(j<0)continue;
      const float e=expf(scores[base+s]-rowmax[r])/denom[r];
#pragma unroll
      for(int c=0;c<CH;++c) {
        const int d=c*32+lane;
        acc[c]=fmaf(e,__bfloat162float(v[off+(long)j*D+d]),acc[c]);
      }
    }
#pragma unroll
    for(int c=0;c<CH;++c)
      out[off+(long)t*D+c*32+lane]=__float2bfloat16(acc[c]);
  }
}

namespace {
inline std::vector<int64_t> shape_of(const torch::Tensor& x) { return x.sizes().vec(); }
}

torch::Tensor nsa(torch::Tensor q,torch::Tensor k,torch::Tensor v) {
  TORCH_CHECK(q.dim()==4&&q.is_cuda()&&q.is_contiguous()&&q.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes());
  TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&k.scalar_type()==at::kBFloat16);
  TORCH_CHECK(v.is_cuda()&&v.is_contiguous()&&v.scalar_type()==at::kBFloat16);
  const int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3);
  TORCH_CHECK(B>0&&H>0&&S>0&&(D==64||D==128),"D must be 64 or 128");
  TORCH_CHECK(S<=8192);
  const int nb=(S+63)/64;
  auto out=torch::empty_like(q);
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 mg(nb,H,B),sg(S,H,B),ag((S+15)/16,H,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  select_pair_kernel<<<sg,8,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H,(Mask2*)masks.data_ptr());
  const int shared_bytes=ROWS*D*2+ROWS*D*2+ROWS*MAXK*4+ROWS*MAXK*2+ROWS*ROWS*4+ROWS*8;
  cudaFuncSetAttribute(reinterpret_cast<const void*>(attend_wmma<64>),cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
  cudaFuncSetAttribute(reinterpret_cast<const void*>(attend_wmma<128>),cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
  if(D==64)attend_wmma<64><<<ag,32,shared_bytes,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  else attend_wmma<128><<<ag,32,shared_bytes,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("nsa",&nsa);}
'''

CUDA_SOURCE=_CUDA_MEAN_SELECT+_CUDA_ATTENTION
KEY=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD=Path(os.getenv('NSA_BUILD_DIR',str(Path.home()/'.cache'/'nsa_rsi')))/KEY
BUILD.mkdir(parents=True,exist_ok=True)
ext=load_inline(name='n'+KEY,cpp_sources='',cuda_sources=CUDA_SOURCE,
  build_directory=str(BUILD),extra_cuda_cflags=['-O3','-std=c++17','--use_fast_math','-gencode=arch=compute_120,code=sm_120'])
class Model(torch.nn.Module):
    def __init__(self,B:int,H:int,S:int,D:int):
        super().__init__()
        self.B,self.H,self.S,self.D=B,H,S,D
        self.register_buffer('_dummy',torch.zeros(1,dtype=torch.bfloat16))
    def forward(self,q,k,v):
        return ext.nsa(q,k,v)

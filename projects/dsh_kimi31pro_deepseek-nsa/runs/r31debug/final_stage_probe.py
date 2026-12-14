"""R31 Q16 BF16 WMMA with genuinely row-major B operands over R23's unchanged selection semantics.

Each warp handles sixteen consecutive real queries. Complete embedding-D QK
fragments precede row-private selected/local causal gating and grouped LSE.
PV reverses the contraction dimensions: key-token is reduced into independent
output-V embedding channels. No physical key or V channel is mixed.
Only this candidate and the public input/reference were used.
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
namespace wmma=nvcuda::wmma;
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

// One warp owns sixteen consecutive queries. Two lanes share gating/LSE work
// for a row but each owns only its own alternating V-embedding dimensions.
// No __syncwarp or WMMA entry depends on an individual row mask.
template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H,float* debug) {
  constexpr int Q=16;
  const int lane=threadIdx.x, row=lane>>1, side=lane&1;
  const int firstQ=blockIdx.x*Q, h=blockIdx.y;
  const int tileCount=min(Q,S-firstQ);
  const int t=firstQ+row;
  const long off=((long)blockIdx.z*H+h)*(long)S*D;
  __shared__ __align__(16) bf qTile[Q*D];  // [query][embedding], row stride D
  __shared__ __align__(16) bf kT[16*64];   // [embedding][local key], row stride 64
  __shared__ __align__(16) bf vT[16*64];   // [output embedding][local key]
  __shared__ __align__(16) float score[Q*64];
  __shared__ __align__(16) bf prob[Q*64];
  __shared__ __align__(16) float blockAcc[Q*D];
  __shared__ Mask2 chosen[Q];
  __shared__ float rowMax[Q],rowDen[Q];
  __shared__ float blockMax[Q],blockDenom[Q];
  unsigned long long unionLo=0ull,unionHi=0ull;

  for(int i=lane;i<Q*D;i+=32) {
    const int r=i/D,d=i%D,qt=firstQ+r;
    qTile[i]=(r<tileCount&&qt<S)?q[off+(long)qt*D+d]:__float2bfloat16(0.f);
  }
  for(int i=lane;i<Q*64;i+=32)score[i]=0.0f;
  __syncwarp(0xffffffffu);
  if(lane<Q) {
    const int qr=lane,qt=firstQ+qr;
    Mask2 cm={0ull,0ull};
    if(qr<tileCount&&qt<S) {
      cm=masks[((long)blockIdx.z*H+h)*S+qt];
      const int lb=qt/64,sb=max(0,qt-63)/64;
      const unsigned long long capLo=(lb<64?(~0ull>>(63-lb)):~0ull);
      const unsigned long long capHi=(lb>=64?(~0ull>>(127-lb)):0ull);
      const unsigned long long localLo=sb<64?(capLo&(~0ull<<sb)):0ull;
      const unsigned long long localHi=sb<64?capHi:(capHi&(~0ull<<max(0,sb-64)));
      unionLo|=cm.lo|localLo;
      unionHi|=cm.hi|localHi;
    }
    chosen[qr]=cm;
  }
  __syncwarp(0xffffffffu);

  // Every lane participates in the same physical-block material enumeration.
  // Selected/local permission remains private in the subsequent qr author.
  for(int sh=1;sh<32;sh<<=1) {
    unionLo|=__shfl_xor_sync(0xffffffffu,unionLo,sh);
    unionHi|=__shfl_xor_sync(0xffffffffu,unionHi,sh);
  }
  __syncwarp(0xffffffffu);
  const Mask2 ownRowMask=chosen[row];
  const Mask2 mine=ownRowMask;
  float m=-INFINITY,denom=0.f,acc[D/2];
#pragma unroll
  for(int d=0;d<D/2;++d)acc[d]=0.f;
  unsigned long long remaining[2]={unionLo,unionHi};
  for(int word=0;word<2;++word) while(remaining[word]) {
    const int b=word*64+__ffsll((long long)remaining[word])-1;
    remaining[word]&=remaining[word]-1ull;
    const bool selected=b<64?(((mine.lo>>b)&1ull)!=0ull)
                            :(((mine.hi>>(b-64))&1ull)!=0ull);
    // Every B operand owns a distinct contiguous embedding16 x token16
    // panel in the 16x64 scratch. Embedding spans are not folded through
    // a 64-wide column offset. A's C retains every preceding D chunk.
    for(int dc=0;dc<D/16;++dc) {
#pragma unroll
      for(int kn=0;kn<4;++kn) {
        for(int i=lane;i<16*64;i+=32)kT[i]=__float2bfloat16(0.f);
        for(int i=lane;i<16*16;i+=32) {
          const int d=i/16,kk=i%16,localKey=kn*16+kk,j=b*64+localKey;
          kT[d*64+localKey]=(j<S)?k[off+(long)j*D+dc*16+d]:__float2bfloat16(0.f);
        }
        __syncwarp(0xffffffffu);
        wmma::fragment<wmma::matrix_a,16,16,16,bf,wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b,16,16,16,bf,wmma::row_major> kb;
        wmma::fragment<wmma::accumulator,16,16,16,float> c;
        if(dc==0)wmma::fill_fragment(c,0.f);
        else wmma::load_matrix_sync(c,score+kn*16,64,wmma::mem_row_major);
        wmma::load_matrix_sync(qa,qTile+dc*16,D);
        wmma::load_matrix_sync(kb,kT+kn*16,64);
        wmma::mma_sync(c,qa,kb,c);
        wmma::store_matrix_sync(score+kn*16,c,64,wmma::mem_row_major);
        __syncwarp(0xffffffffu);
      }
      // Publishing all four panels prevents an in-place C partial being
      // consumed before another fragment iteration's store has landed.
      __syncwarp(0xffffffffu);
    }

    if(debug && !blockIdx.x && !blockIdx.y && !blockIdx.z && lane==0) {
      debug[0]=0.f;
      for(int d=0;d<D;++d)debug[0]=fmaf(__bfloat162float(q[off+d]),__bfloat162float(k[off+d]),debug[0]);
      debug[1]=score[0];debug[2]=(float)unionLo;debug[3]=(float)chosen[0].lo;
      for(int d=0;d<D;++d)debug[8+d]=0.f;
      for(int d=0;d<D;++d)debug[8+d]=__bfloat162float(v[off+d]);
    }
    // Scalar gating work has sixteen independent authors, never a 16-lane
    // masked WMMA: one lane per completed row handles all 64 local positions.
    // Other lanes retain zero local stats while warp-wide PV is unconditional.
    float bm=-INFINITY, bd=0.f;
    if(lane<Q) {
      const int qr=lane,qt=firstQ+qr;
      const Mask2 cm=chosen[qr];
      const bool selected=(b<64)?(((cm.lo>>b)&1ull)!=0ull):(((cm.hi>>(b-64))&1ull)!=0ull);
      const int first=qr<tileCount?(selected?b*64:max(b*64,qt-63)):b*64+64;
      for(int kk=0;kk<64;++kk) {
        const int j=b*64+kk;
        const bool valid=qr<tileCount&&j>=first&&j<=qt&&j<S;
        const float fs=valid?rsqrtf((float)D)*score[qr*64+kk]:-INFINITY;
        score[qr*64+kk]=fs;
        if(valid)bm=fmaxf(bm,fs);
      }
      for(int kk=0;kk<64;++kk) {
        const float fs=score[qr*64+kk];
        const bool valid=fs!=-INFINITY;
        const float p=valid?expf(fs-bm):0.f;
        prob[qr*64+kk]=__float2bfloat16(p);
        if(valid)bd+=p;
      }
      blockMax[qr]=bm;blockDenom[qr]=bd;
    }
    __syncwarp(0xffffffffu);

    if(debug && !blockIdx.x && !blockIdx.y && !blockIdx.z && lane==0) {
      debug[4]=blockMax[0];debug[5]=blockDenom[0];
      debug[6]=score[0];debug[7]=__bfloat162float(prob[0]);debug[72]=__bfloat162float(prob[64]);
    }
    bm=blockMax[row];bd=blockDenom[row];
    for(int i=lane;i<Q*D;i+=32)blockAcc[i]=0.f;
    __syncwarp(0xffffffffu);
    // PV keeps its separate isolated-test rowA with col-major outputdim storage; ldm=64.
    for(int dc=0;dc<D/16;++dc) {
#pragma unroll
      for(int kt=0;kt<4;++kt) {
        for(int i=lane;i<16*16;i+=32) {
          const int d=i/16,kk=kt*16+i%16,j=b*64+kk;
          vT[d*64+kk]=(j<S)?v[off+(long)j*D+dc*16+d]:__float2bfloat16(0.f);
        }
        __syncwarp(0xffffffffu);
        wmma::fragment<wmma::matrix_a,16,16,16,bf,wmma::row_major> pa;
        wmma::fragment<wmma::matrix_b,16,16,16,bf,wmma::col_major> vb;
        wmma::fragment<wmma::accumulator,16,16,16,float> c;
        if(kt==0)wmma::fill_fragment(c,0.f);
        else wmma::load_matrix_sync(c,blockAcc+dc*16,D,wmma::mem_row_major);
        wmma::load_matrix_sync(pa,prob+kt*16,64);
        wmma::load_matrix_sync(vb,vT+kt*16,64);
        wmma::mma_sync(c,pa,vb,c);
        wmma::store_matrix_sync(blockAcc+dc*16,c,D,wmma::mem_row_major);
        __syncwarp(0xffffffffu);
      }
    }

    if(debug && !blockIdx.x && !blockIdx.y && !blockIdx.z && lane==0) {
      for(int d=0;d<D;++d)debug[73+d]=blockAcc[d];
    }
    if(side==0) {
      const float newM=fmaxf(m,bm);
      const float oldC=m==-INFINITY?0.f:expf(m-newM);
      const float blockC=bm==-INFINITY?0.f:expf(bm-newM);
      denom=denom*oldC+bd*blockC;
#pragma unroll
      for(int d=0;d<D;d+=2)
        acc[d/2]=acc[d/2]*oldC+blockAcc[row*D+d]*blockC;
      m=newM;
      rowMax[row]=m;
      rowDen[row]=denom;
    }
    __syncwarp(0xffffffffu);
    if(side==1) {
      const float newM=rowMax[row];
      const float oldC=m==-INFINITY?0.f:expf(m-newM);
      const float blockC=bm==-INFINITY?0.f:expf(bm-newM);
      denom=denom*oldC+bd*blockC;
#pragma unroll
      for(int d=1;d<D;d+=2)
        acc[d/2]=acc[d/2]*oldC+blockAcc[row*D+d]*blockC;
      m=newM;
    }
    __syncwarp(0xffffffffu);
  }
  if(debug && !blockIdx.x && !blockIdx.y && !blockIdx.z && lane<2) {
    debug[137+lane]=acc[0];debug[139+lane]=denom;
  }
  __syncwarp(0xffffffffu);
  if(row<tileCount) {
#pragma unroll
    for(int d=side;d<D;d+=2)
      out[off+(long)t*D+d]=__float2bfloat16(denom>0.f?acc[d/2]/denom:0.f);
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
  dim3 mg(nb,H,B),sg((S+7)/8,H,B),ag((S+15)/16,H,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  if(D==64)select_tile_kernel<64><<<sg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),mean.data_ptr<float>(),S,H,(Mask2*)masks.data_ptr());
  else select_tile_kernel<128><<<sg,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),mean.data_ptr<float>(),S,H,(Mask2*)masks.data_ptr());
  if(D==64) attend_kernel<64><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H,nullptr);
  else attend_kernel<128><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
    (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H,nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
std::vector<torch::Tensor> nsa_probe(torch::Tensor q,torch::Tensor k,torch::Tensor v) {
  TORCH_CHECK(q.size(0)==1 && q.size(1)==1 && q.size(2)==1 && q.size(3)==64,"one query D64");
  auto out=torch::empty_like(q);
  auto mean=torch::empty({1,1,1,64},q.options().dtype(at::kFloat));
  auto masks=torch::empty({1,1,1,2},q.options().dtype(at::kLong));
  auto stage=torch::zeros({144},q.options().dtype(at::kFloat));
  auto stream=at::cuda::getCurrentCUDAStream();
  mean_kernel<<<dim3(1,1,1),64,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),1,64,1);
  select_tile_kernel<64><<<dim3(1,1,1),32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),mean.data_ptr<float>(),1,1,(Mask2*)masks.data_ptr());
  attend_kernel<64><<<dim3(1,1,1),32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),(const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),1,1,stage.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  cudaError_t status=cudaStreamSynchronize(stream);
  TORCH_CHECK(status==cudaSuccess,cudaGetErrorString(status));
  return {out,stage};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("nsa",&nsa);m.def("probe",&nsa_probe);}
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

"""R50: narrowly shared full-selected raw full-D D64 scores, otherwise R49.

Only a full causal 64-token block genuinely selected by EVERY active private
query in an eight-query group can share a 16-real-K x (up to)8-real-private-Q
BF16 WMMA precompute. Four D16 fragments complete every pair's own 64D q·k
before its raw scalar is published. Each query keeps its own softmax m and
denominator, and each V-D output is independently normalized with that SAME
selected physical key. Partial/local/different-selected blocks fall back to
R49's own complete-D scalar route; D128's full-D scalar route is untouched.
Readable tile unions never become permission, and no future keys are accepted.
This is a real full forward; it owns no native timing or canonical PASS yet.
"""
# Read/manufacture clean from verified R49; no other model-derived source used.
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


#include <tuple>
// Precompute only full 64-token blocks explicitly selected by EVERY active
// private query in an 8-query group. No readable tile union is authorization.
// All 64 embedding dimensions finish for each real K × real private-Q score
// before the score workspace is published. The downstream per-Q softmax and
// separately normalized V-D accumulator updates remain exactly the parent's.
__global__ __launch_bounds__(32) void common_selected_prepare(
    const bf* q,const bf* k,const Mask2* masks,float* scores_out,
    short* block_ids,int* counts,int S,int H) {
  constexpr int QC=8, BCAP=8, D=64;
  const int lane=threadIdx.x, h=blockIdx.y;
  const int first=blockIdx.x*QC;
  const int nq=min(QC,S-first);
  const int groups=(S+QC-1)/QC;
  const long bh=(long)blockIdx.z*H+blockIdx.y;
  const int group=(int)(bh*groups+blockIdx.x);
  const int full_block_limit=first/64; // last token(end) <=earliest private t
  __shared__ __align__(16) bf qmat[16*D];
  __shared__ float cm[16*16];
  for(int ix=lane;ix<16*D;ix+=32) {
    const int chunk=ix/(16*16), col=(ix/16)%16, within=ix&15;
    // Exact col-major layout proved in the raw 16K×8Q primitive.
    // Inactive columns are zero but are NEVER an alias for a real q.
    qmat[ix]=(col<nq) ? q[bh*(long)S*D+(long)(first+col)*D+chunk*16+within]
                      : __float2bfloat16(0.0f);
  }
  __syncwarp();
  int common_count=0;
  for(int b=0;b<full_block_limit;++b) {
    bool every_q_selected=true;
    for(int qi=0;qi<nq;++qi) {
      const Mask2 own=masks[(bh*S+first+qi)];
      const bool ownbit=(b<64) ? ((own.lo>>b)&1ull) : ((own.hi>>(b-64))&1ull);
      if(!ownbit) {every_q_selected=false;break;}
    }
    if(!every_q_selected)continue;
    if(common_count>=BCAP) {
      // Defensive overflow: discard ALL shortcut identity for this group, letting
      // the original parent selected/local path handle every physical key once.
      if(lane==0)counts[group]=-1;
      return;
    }
    const int slot=common_count++;
    for(int qi=0;qi<nq;++qi)
      block_ids[(bh*S+first+qi)*QC+slot]=(short)b;
    // Process ALL FOUR 16-key tiles of the selected full 64-token block.
    // Each actual physical key owns its full 64-D q·k accumulation before
    // normalization of its corresponding independent output V-D channels.
    // Do NOT repeat the first tile for another physical key's score.
    for(int tile=0;tile<64;tile+=16) {
      wmma::fragment<wmma::accumulator,16,16,16,float> accum;
      wmma::fill_fragment(accum,0.0f);
#pragma unroll
      for(int d=0;d<D;d+=16) {
        wmma::fragment<wmma::matrix_a,16,16,16,bf,wmma::row_major> af;
        wmma::fragment<wmma::matrix_b,16,16,16,bf,wmma::col_major> bfm;
        wmma::load_matrix_sync(af,k+bh*(long)S*D+(long)(b*64+tile)*D+d,D);
        wmma::load_matrix_sync(bfm,qmat+d*16,16);
        wmma::mma_sync(accum,af,bfm,accum);
      }
      wmma::store_matrix_sync(cm,accum,16,wmma::mem_row_major);
      __syncwarp();
      for(int ix=lane;ix<nq*16;ix+=32) {
        const int qi=ix/16, key=ix&15;
        scores_out[((group*8+slot)*8+qi)*64+tile+key]=cm[key*16+qi];
      }
      __syncwarp();
    }
    // No normalized state is updated here. PUBLISH raw full-D scalars only.
    // This does not add selected-local overlap or future-token ownership.
    __syncwarp();
  }
  if(lane==0)counts[group]=common_count;
}

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>
make_common_scores(torch::Tensor q,torch::Tensor k,const Mask2* masks,int S,int H) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && q.is_contiguous() && k.is_contiguous());
  TORCH_CHECK(q.size(3)==64,"These shared scores are whole D64 only");
  const int B=q.size(0), groups=(S+7)/8;
  auto raw=torch::empty({B,H,groups,8,8,64},q.options().dtype(at::kFloat));
  auto slots=torch::empty({B,H,S,8},q.options().dtype(at::kShort));
  auto count=torch::empty({B,H,groups},q.options().dtype(at::kInt));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 grid(groups,H,B);
  common_selected_prepare<<<grid,32,0,stream>>>((const bf*)q.data_ptr(),
    (const bf*)k.data_ptr(),masks,raw.data_ptr<float>(),slots.data_ptr<short>(),
    count.data_ptr<int>(),S,H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {raw,slots,count};
}

template<int D> __global__ __launch_bounds__(32) void attend_kernel(
    const bf* q,const bf* k,const bf* v,const Mask2* masks,bf* out,int S,int H,const float* shared_scores,const short* shared_slots,const int* shared_counts) {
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
      const int qcol=t&7;
      const int common_group=(int)(((long)blockIdx.z*H+h)*((S+7)/8)+(t>>3));
      const int available=shared_counts[common_group];
      int shared_slot=-1;
      if(available>0) {
#pragma unroll
        for(int c=0;c<8;++c) {
          if(c<available && shared_slots[(((long)blockIdx.z*H+h)*S+t)*8+c]!=(short)b)continue;
          if(c<available) {shared_slot=c;break;}
        }
      }
      // For EACH real physical 16-key group, first obtain its finished complete-D
      // scalar for this own q, THEN run this same q's normalized V-D updates.
      for(int group=0;group<64;group+=16) {
      if(shared_slot>=0) {
        // Only this q's OWN truly selected, fully causal whole64D raw values.
        for(int i=l;i<16;i+=32)
          scores[i*16]=shared_scores[((common_group*8+shared_slot)*8+qcol)*64+group+i];
        __syncwarp();
      } else {
        // Strict fallback retains the full original 64D WMMA calculation.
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
      }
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
  if(D==64) {
    // Same CUDA stream publishes only independently completed all-D fields
    // once before their selected query consumes per-Q normalized weights.
    auto [shared_raw,shared_slots,shared_counts]=make_common_scores(q,k,(Mask2*)masks.data_ptr(),S,H);
    attend_kernel<64><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
      (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H,
      shared_raw.data_ptr<float>(),shared_slots.data_ptr<short>(),shared_counts.data_ptr<int>());
  } else {
    // Whole-D128 packed scalar path remains exactly the parent's proven fallback.
    attend_kernel<128><<<ag,32,0,stream>>>((const bf*)q.data_ptr(),(const bf*)k.data_ptr(),
      (const bf*)v.data_ptr(),(const Mask2*)masks.data_ptr(),(bf*)out.data_ptr(),S,H,
      nullptr,nullptr,nullptr);
  }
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


// Independent implementation for the public MegaQwen Decode problem.
// Four static Qwen-geometry decode layers; no grid-wide barriers.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
#include <memory>
#include <tuple>
#include <utility>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int NUM_KV_G=8;
void check_graph(cudaError_t status,const char *where){TORCH_CHECK(status==cudaSuccess,"CUDA graph ",where,": ",cudaGetErrorString(status));}
constexpr int H=1024, I=3072, NQ=16, D=128, W=8;
constexpr float EPS=1e-6f, AS=0.08838834764831845f;
using bf=__nv_bfloat16;
__device__ __forceinline__ float f(bf x) {return __bfloat162float(x);}
__device__ __forceinline__ float rsum(float x) {
#pragma unroll
  for(int o=16;o;o>>=1) x+=__shfl_xor_sync(0xffffffffu,x,o);
  return x;
}
__device__ __forceinline__ float dot(const bf *row,const float *x,int n,int lane) {
  float sum=0;
  for(int j=lane*8;j<n;j+=256) {
    uint4 u=__ldg(reinterpret_cast<const uint4*>(row+j));
    const bf *w=reinterpret_cast<const bf*>(&u);
    const float4 a=*reinterpret_cast<const float4*>(x+j);
    const float4 b=*reinterpret_cast<const float4*>(x+j+4);
    const float wa[8]={f(w[0]),f(w[1]),f(w[2]),f(w[3]),f(w[4]),f(w[5]),f(w[6]),f(w[7])};
    sum+=wa[0]*a.x+wa[1]*a.y+wa[2]*a.z+wa[3]*a.w+wa[4]*b.x+wa[5]*b.y+wa[6]*b.z+wa[7]*b.w;
  }
  return rsum(sum);
}
__global__ void input_norm_kernel(const bf *previous,const bf *noise,const bf *w,float *norm) {
  // Exact R2 entry: FP32 half mix once per decode step, BF16 round, then FP32.
  // noise==nullptr is the other layers' exact BF16->FP32 conversion.
  float x[4];
  __shared__ float red[W];
  float sum=0;
#pragma unroll
  for(int j=0;j<4;++j){
    int i=threadIdx.x*4+j;
    x[j]=(noise!=nullptr)?f(__float2bfloat16(.5f*f(previous[i])+.5f*f(noise[i]))):f(previous[i]);
    sum+=x[j]*x[j];
  }
  // Same 256-thread per-four indices, warp shuffle then eight-warp tree as R2.
  sum=rsum(sum);
  if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sum;
  __syncthreads();
  if(threadIdx.x<32){
    float s=threadIdx.x<W?red[threadIdx.x]:0;s=rsum(s);
    if(threadIdx.x==0)red[0]=rsqrtf(s/float(H)+EPS);
  }
  __syncthreads();
  const float inv=red[0];
#pragma unroll
  for(int j=0;j<4;++j){int i=threadIdx.x*4+j;norm[i]=x[j]*inv*f(w[i]);}
}
__global__ void norm_kernel(const float *x,const bf *w,float *norm) {
  __shared__ float red[W];
  float sum=0;
  for(int j=threadIdx.x;j<H;j+=blockDim.x){float z=x[j];sum+=z*z;}
  sum=rsum(sum);
  if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sum;
  __syncthreads();
  if(threadIdx.x<32){
    float s=threadIdx.x<W?red[threadIdx.x]:0;s=rsum(s);
    if(threadIdx.x==0)red[0]=rsqrtf(s/float(H)+EPS);
  }
  __syncthreads();
  for(int j=threadIdx.x;j<H;j+=blockDim.x)norm[j]=x[j]*red[0]*f(w[j]);
}
__global__ void qkv_kernel(const float *x,const bf *q,const bf *k,const bf *v,float *qo,float *ko,float *vo) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row>=4096)return;
  const bf *w=row<2048?q+row*H:(row<3072?k+(row-2048)*H:v+(row-3072)*H);
  float s=dot(w,x,H,lane);
  if(lane==0){if(row<2048)qo[row]=s;else if(row<3072)ko[row-2048]=s;else vo[row-3072]=s;}
}
__global__ void qk_rope_cache_kernel(float *q,const float *k,const float *v,const bf *qw,const bf *kw,const float *co,const float *si,bf *kc,bf *vc,int position,int maxSeq) {
  int head=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(head>=24)return;
  bool iq=head<NQ,lo=lane<16;
  int h=iq?head:head-NQ;
  const float *raw=iq?q+h*D:k+h*D;
  const bf *nw=iq?qw:kw;
  float a[4],sum=0;
#pragma unroll
  for(int j=0;j<4;++j){a[j]=raw[lane*4+j];sum+=a[j]*a[j];}
  // Q/K RMSNorm must include all 128 dimensions (every lane), not just four.
  float scale=rsqrtf(rsum(sum)/float(D)+EPS);
#pragma unroll
  for(int j=0;j<4;++j)a[j]*=scale*f(nw[lane*4+j]);
  bf *kp=kc+((long long)h*maxSeq+position)*D;
  bf *vp=vc+((long long)h*maxSeq+position)*D;
#pragma unroll
  for(int j=0;j<4;++j){
    int d=lane*4+j;float other=__shfl_sync(0xffffffffu,a[j],lo?lane+16:lane-16);
    float c=co[(long long)position*64+d%64],s=si[(long long)position*64+d%64];
    float y=lo?a[j]*c-other*s:other*s+a[j]*c;
    if(iq)q[h*D+d]=y;
    else{kp[d]=__float2bfloat16(y);vp[d]=__float2bfloat16(v[h*D+d]);}
  }
}
__global__ void attention_kernel(const float *q,const bf *kc,const bf *vc,float *out,int len,int maxSeq) {
  __shared__ float qs[D],mx[W],su[W],partials[W][D];
  int head=blockIdx.x,kv=head/2,wid=threadIdx.x>>5,lane=threadIdx.x&31;
  for(int d=threadIdx.x;d<D;d+=blockDim.x)qs[d]=q[head*D+d];
  __syncthreads();
  const bf *kh=kc+(long long)kv*maxSeq*D,*vh=vc+(long long)kv*maxSeq*D;
  float m=-INFINITY,l=0,acc[4]={0,0,0,0},qq[4];
#pragma unroll
  for(int j=0;j<4;++j)qq[j]=qs[lane*4+j];
  for(int p=wid;p<len;p+=W){
    uint2 ku=__ldg(reinterpret_cast<const uint2*>(kh+(long long)p*D+lane*4));
    uint2 vu=__ldg(reinterpret_cast<const uint2*>(vh+(long long)p*D+lane*4));
    const bf *kb=reinterpret_cast<const bf*>(&ku),*vb=reinterpret_cast<const bf*>(&vu);
    float score=0;
#pragma unroll
    for(int j=0;j<4;++j)score+=qq[j]*f(kb[j]);
    score=rsum(score)*AS;
    float nm=fmaxf(m,score),em=expf(m-nm),ew=expf(score-nm);l=l*em+ew;
#pragma unroll
    for(int j=0;j<4;++j)acc[j]=acc[j]*em+ew*f(vb[j]);
    m=nm;
  }
  if(lane==0){mx[wid]=m;su[wid]=l;}
#pragma unroll
  for(int j=0;j<4;++j)partials[wid][lane*4+j]=acc[j];
  __syncthreads();
  if(wid==0){
    float gm=-INFINITY,total=0,o[4]={0,0,0,0};
#pragma unroll
    for(int w=0;w<W;++w)gm=fmaxf(gm,mx[w]);
    for(int w=0;w<W;++w)if(mx[w]>-INFINITY){float sc=expf(mx[w]-gm);total+=su[w]*sc;
#pragma unroll
      for(int j=0;j<4;++j)o[j]+=partials[w][lane*4+j]*sc;
    }
#pragma unroll
    for(int j=0;j<4;++j)out[head*D+lane*4+j]=o[j]/total;
  }
}
__global__ void o_kernel(const float *x,const bf *w,const bf *prior,const bf *noise,float *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<H){
    float s=dot(w+row*NQ*D,x,NQ*D,lane);
    if(lane==0){
      // No intermediate FP32 residual: reconstruct only the original BF16
      // layer input. The returned O sum stays FP32 for down_kernel.
      float r=(noise!=nullptr)?f(__float2bfloat16(.5f*f(prior[row])+.5f*f(noise[row]))):f(prior[row]);
      out[row]=r+s;
    }
  }
}
__global__ void gateup_kernel(const float *x,const bf *g,const bf *u,float *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<I){float gs=dot(g+row*H,x,H,lane),us=dot(u+row*H,x,H,lane);if(lane==0)out[row]=(gs/(1.f+expf(-gs)))*us;}
}
__global__ void down_kernel(const float *x,const bf *w,const float *res,bf *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<H){float s=dot(w+row*I,x,I,lane);if(lane==0)out[row]=__float2bfloat16(res[row]+s);}
}
// Optional GQA-pair attention for the public MegaQwen Decode geometry.
// Include this file from the selected candidate; it is not a Python extension.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Distinct names keep this helper safe to include beside the r0 definitions.
namespace gqa_shared_detail {
using BF = __nv_bfloat16;
static constexpr int NQ_GQA = 16;
static constexpr int NKV = 8;
static constexpr int D_GQA = 128;
static constexpr int W_GQA = 8;
static constexpr float AS_GQA = 0.08838834764831845f;
static_assert(NQ_GQA == 2 * NKV, "Qwen GQA has two Q heads per KV head");
static_assert(W_GQA * 32 == 256 && D_GQA == 128, "partial launch must be eight warps");

__device__ __forceinline__ float to_float(BF x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

struct Workspace {
  float q[2][D_GQA];
  float m[2][W_GQA];       // First index is the Q head within this KV pair.
  float l[2][W_GQA];
  float weighted[2][W_GQA][D_GQA];
};
static constexpr int shared_bytes = static_cast<int>(sizeof(Workspace));
} // namespace gqa_shared_detail

// Launch grid.x = NKV * min(splits, len), block = 256 threads.
// q: [16][128] FP32; Ks/Vs: [KV head][maxSeq][128] BF16 (contiguous).
// part: [actual splits][16][128] FP32, with the global Q-head row as the
//       second coordinate (2*kv + within-pair, NOT the KV head).
// ms/ls: [actual splits][16] FP32, sharing that exact Q-head row mapping.
// Each partial stores m, sum(exp(score-m)), and sum(exp(score-m)*V).
__global__ void gqa_shared_attention(
    const float *__restrict__ q,
    const gqa_shared_detail::BF *__restrict__ Ks,
    const gqa_shared_detail::BF *__restrict__ Vs,
    float *__restrict__ part, float *__restrict__ ms,
    float *__restrict__ ls, int len, int maxSeq, int splits, int sms) {
  using namespace gqa_shared_detail;
  extern __shared__ float gqa_shared_smem[];
  if (sms < static_cast<int>(sizeof(Workspace))) return;
  Workspace &workspace = *reinterpret_cast<Workspace *>(gqa_shared_smem);

  // Positive len and splits are required; the caller supplies no empty KV.
  // Empty splits are excluded even when more splits than len were requested.
  const int active_splits = splits < len ? splits : len;
  const int split = static_cast<int>(blockIdx.x) % active_splits;
  const int kv = static_cast<int>(blockIdx.x) / active_splits;
  const int q0 = kv * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int d = tid; d < D_GQA; d += static_cast<int>(blockDim.x)) {
    workspace.q[0][d] = __ldg(q + q0 * D_GQA + d);
    workspace.q[1][d] = __ldg(q + (q0 + 1) * D_GQA + d);
  }
  __syncthreads();

  // One independent K position is read by both half-warps. Each half owns its
  // own Q head, reducing only among the 16 lanes with identical dimensions.
  // The V ownership remains each lane's original four-dimensional channel.
  const int score_lane = lane & 15;
  const int local_q_head = (lane >> 4) & 1;
  float q_local[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    q_local[j] = workspace.q[local_q_head][score_lane * 8 + j];
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};
  float weighted[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                          {0.0f, 0.0f, 0.0f, 0.0f}};

  // Balanced consecutive partition, including its one-position remainder rows.
  const int base = len / active_splits;
  const int rem = len % active_splits;
  const int begin = base * split + (split < rem ? split : rem);
  const int end = begin + base + (split < rem ? 1 : 0);
  const long long cache_head = static_cast<long long>(kv) * maxSeq * D_GQA;
  const BF *kh = Ks + cache_head;
  const BF *vh = Vs + cache_head;

  // W_GQA=8 warps scan globally strided positions, not eight independent splits.
  for (int p = begin + warp; p < end; p += W_GQA) {
    const long long offset = static_cast<long long>(p) * D_GQA + score_lane * 8;
    const uint4 kr = __ldg(reinterpret_cast<const uint4 *>(kh + offset));
    const uint2 vr = __ldg(reinterpret_cast<const uint2 *>(vh + static_cast<long long>(p) * D_GQA + lane * 4));
    const BF *kb = reinterpret_cast<const BF *>(&kr);
    const BF *vb = reinterpret_cast<const BF *>(&vr);
    float key[8];
    float value[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) key[j] = to_float(kb[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // V's per-lane offset remains the parent's four-dimensional channel.
      value[j] = to_float(vb[j]);
    }
    float partial = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) partial += q_local[j] * key[j];
    // Four independent 16-lane reductions cannot blend independent Q heads.
#pragma unroll
    for (int offset = 8; offset; offset >>= 1)
      partial += __shfl_xor_sync(0xffffffffu, partial, offset);
    const float own_score = partial * AS_GQA;
    const float peer = __shfl_xor_sync(0xffffffffu, own_score, 16);
    const float scores[2] = {
        local_q_head == 0 ? own_score : peer,
        local_q_head == 1 ? own_score : peer};

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float score = scores[h];
      const float new_m = fmaxf(m[h], score);
      const float old_weight = expf(m[h] - new_m);
      const float new_weight = expf(score - new_m);
      l[h] = l[h] * old_weight + new_weight;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        weighted[h][j] = weighted[h][j] * old_weight + new_weight * value[j];
      m[h] = new_m;
    }
  }

  // A warp without a position keeps -INFINITY, zero l, and a zero numerator.
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      workspace.m[h][warp] = m[h];
      workspace.l[h][warp] = l[h];
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      workspace.weighted[h][warp][lane * 4 + j] = weighted[h][j];
  }
  __syncthreads();

  // Reduce only this split's eight warp states. W_GQAarp h merges Q head q0+h.
  if (warp < 2) {
    const int head = q0 + warp;
    float global_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) global_m = fmaxf(global_m, workspace.m[warp][w]);
    float denominator = 0.0f;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) {
      const float mw = workspace.m[warp][w];
      if (mw > -INFINITY) {
        const float scale = expf(mw - global_m);
        denominator += workspace.l[warp][w] * scale;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sum[j] += workspace.weighted[warp][w][lane * 4 + j] * scale;
      }
    }
    const long long row = static_cast<long long>(split) * NQ_GQA + head;
    if (lane == 0) {
      ms[row] = global_m;
      ls[row] = denominator;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[row * D_GQA + lane * 4 + j] = sum[j];
  }
}

// One block per Q head: one thread owns a feature and merges all S partials.
// Launch grid.x = 16, block = 128, on the same stream as the partial kernel.
__global__ void gqa_shared_merge(
    const float *__restrict__ part, const float *__restrict__ ms,
    const float *__restrict__ ls, float *__restrict__ out, int len, int splits) {
  using namespace gqa_shared_detail;
  const int head = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (d < D_GQA) {
    const int active_splits = splits < len ? splits : len;
    float global_m = -INFINITY;
    for (int s = 0; s < active_splits; ++s)
      global_m = fmaxf(global_m, ms[static_cast<long long>(s) * NQ_GQA + head]);

    float denominator = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
      const long long row = static_cast<long long>(s) * NQ_GQA + head;
      const float m = ms[row];
      if (m > -INFINITY) {
        // Relative weights preserve the online-softmax numerator at global_m.
        const float scale = expf(m - global_m);
        denominator += ls[row] * scale;
        sum += part[row * D_GQA + d] * scale;
      }
    }
    // nonempty len/partition => some m is finite and denominator > 0.
    out[head * D_GQA + d] = sum / denominator;
  }
}

__global__ void gqa_pair_complete(
    const float *__restrict__ q,
    const gqa_shared_detail::BF *__restrict__ Ks,
    const gqa_shared_detail::BF *__restrict__ Vs,
    float *__restrict__ out, int len, int maxSeq, int splits, int sms) {
  using namespace gqa_shared_detail;
  extern __shared__ float gqa_shared_smem[];
  if (sms < static_cast<int>(sizeof(Workspace))) return;
  Workspace &workspace = *reinterpret_cast<Workspace *>(gqa_shared_smem);

  // Positive len and splits are required; the caller supplies no empty KV.
  // Empty splits are excluded even when more splits than len were requested.
  const int active_splits = splits < len ? splits : len;
  const int split = static_cast<int>(blockIdx.x) % active_splits;
  const int kv = static_cast<int>(blockIdx.x) / active_splits;
  const int q0 = kv * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int d = tid; d < D_GQA; d += static_cast<int>(blockDim.x)) {
    workspace.q[0][d] = __ldg(q + q0 * D_GQA + d);
    workspace.q[1][d] = __ldg(q + (q0 + 1) * D_GQA + d);
  }
  __syncthreads();

  // One independent K position is read by both half-warps. Each half owns its
  // own Q head, reducing only among the 16 lanes with identical dimensions.
  // The V ownership remains each lane's original four-dimensional channel.
  const int score_lane = lane & 15;
  const int local_q_head = (lane >> 4) & 1;
  float q_local[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    q_local[j] = workspace.q[local_q_head][score_lane * 8 + j];
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};
  float weighted[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                          {0.0f, 0.0f, 0.0f, 0.0f}};

  // Balanced consecutive partition, including its one-position remainder rows.
  const int base = len / active_splits;
  const int rem = len % active_splits;
  const int begin = base * split + (split < rem ? split : rem);
  const int end = begin + base + (split < rem ? 1 : 0);
  const long long cache_head = static_cast<long long>(kv) * maxSeq * D_GQA;
  const BF *kh = Ks + cache_head;
  const BF *vh = Vs + cache_head;

  // W_GQA=8 warps scan globally strided positions, not eight independent splits.
  for (int p = begin + warp; p < end; p += W_GQA) {
    const long long offset = static_cast<long long>(p) * D_GQA + score_lane * 8;
    const uint4 kr = __ldg(reinterpret_cast<const uint4 *>(kh + offset));
    const uint2 vr = __ldg(reinterpret_cast<const uint2 *>(vh + static_cast<long long>(p) * D_GQA + lane * 4));
    const BF *kb = reinterpret_cast<const BF *>(&kr);
    const BF *vb = reinterpret_cast<const BF *>(&vr);
    float key[8];
    float value[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) key[j] = to_float(kb[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // V's per-lane offset remains the parent's four-dimensional channel.
      value[j] = to_float(vb[j]);
    }
    float partial = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) partial += q_local[j] * key[j];
    // Four independent 16-lane reductions cannot blend independent Q heads.
#pragma unroll
    for (int offset = 8; offset; offset >>= 1)
      partial += __shfl_xor_sync(0xffffffffu, partial, offset);
    const float own_score = partial * AS_GQA;
    const float peer = __shfl_xor_sync(0xffffffffu, own_score, 16);
    const float scores[2] = {
        local_q_head == 0 ? own_score : peer,
        local_q_head == 1 ? own_score : peer};

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float score = scores[h];
      const float new_m = fmaxf(m[h], score);
      const float old_weight = expf(m[h] - new_m);
      const float new_weight = expf(score - new_m);
      l[h] = l[h] * old_weight + new_weight;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        weighted[h][j] = weighted[h][j] * old_weight + new_weight * value[j];
      m[h] = new_m;
    }
  }

  // A warp without a position keeps -INFINITY, zero l, and a zero numerator.
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      workspace.m[h][warp] = m[h];
      workspace.l[h][warp] = l[h];
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      workspace.weighted[h][warp][lane * 4 + j] = weighted[h][j];
  }
  __syncthreads();

  // Reduce only this split's eight warp states. W_GQAarp h merges Q head q0+h.
  if (warp < 2) {
    const int head = q0 + warp;
    float global_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) global_m = fmaxf(global_m, workspace.m[warp][w]);
    float denominator = 0.0f;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) {
      const float mw = workspace.m[warp][w];
      if (mw > -INFINITY) {
        const float scale = expf(mw - global_m);
        denominator += workspace.l[warp][w] * scale;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sum[j] += workspace.weighted[warp][w][lane * 4 + j] * scale;
      }
    }
    for(int j=0;j<4;++j)
      out[head * D_GQA + lane * 4 + j] = sum[j] / denominator;
  }
}


bf *bfptr(const torch::Tensor &t) {
  return reinterpret_cast<bf *>(t.data_ptr<c10::BFloat16>());
}
float *fptr(const torch::Tensor &t) { return t.data_ptr<float>(); }
void step(std::vector<torch::Tensor> w,std::vector<torch::Tensor> s,
          torch::Tensor previous,torch::Tensor noise,
          std::vector<torch::Tensor> k,std::vector<torch::Tensor> v,
          torch::Tensor co,torch::Tensor si,int64_t position,int64_t maxSeq) {
  TORCH_CHECK(w.size()==44 && s.size()==13 && k.size()==4 && v.size()==4,"descriptor size");
  TORCH_CHECK(position>=0 && position<maxSeq,"cache position out of range");
  const int sizes[13]={1024,1024,1024,1024,2048,1024,1024,2048,1024,3072,262144,2048,2048};
  for(int i=0;i<13;++i){
    TORCH_CHECK(s[i].is_cuda() && s[i].is_contiguous() && s[i].numel()==sizes[i],"scratch ",i," shape/layout");
    TORCH_CHECK(s[i].scalar_type()==((i==1||i==2)?torch::kBFloat16:torch::kFloat32),"scratch ",i," dtype");
  }
  for(auto const &t:w)TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16,"weights");
  TORCH_CHECK(previous.is_cuda() && previous.is_contiguous() && previous.scalar_type()==torch::kBFloat16 && previous.numel()==H,"hidden");
  TORCH_CHECK(noise.is_cuda() && noise.is_contiguous() && noise.scalar_type()==torch::kBFloat16 && noise.numel()==H,"noise");
  for(auto const &t:{co,si})TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kFloat32,"rope table");
  for(auto const &t:{k[0],v[0]})TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16,"cache");
  auto stream=c10::cuda::getCurrentCUDAStream().stream();
  bf *outputs[4]={bfptr(s[1]),bfptr(s[2]),bfptr(s[1]),bfptr(previous)};
  const bf *entry_noise=bfptr(noise);
  for(int l=0;l<4;++l) {
    bf *input = (l==0)?bfptr(previous):outputs[l-1];
    bf *output = outputs[l];
    // One noise mix at model entry only. Layer 3 still reads pre-layer s1;
    // down writes previous only after that O residual has been consumed.
    input_norm_kernel<<<1,256,0,stream>>>(input,(l==0)?entry_noise:nullptr,bfptr(w[l*11]),fptr(s[3]));
    qkv_kernel<<<512,256,0,stream>>>(fptr(s[3]),bfptr(w[l*11+1]),bfptr(w[l*11+2]),bfptr(w[l*11+3]),fptr(s[4]),fptr(s[5]),fptr(s[6]));
    qk_rope_cache_kernel<<<3,256,0,stream>>>(fptr(s[4]),fptr(s[5]),fptr(s[6]),bfptr(w[l*11+4]),bfptr(w[l*11+5]),fptr(co),fptr(si),bfptr(k[l]),bfptr(v[l]),position,maxSeq);
    
    int ctx=(int)position+1;
    // R9's measured balanced KV ranges. m/l/numerator and every valid
    // position are unchanged; only their independent scheduling ranges differ.
    int splits;
    if(ctx<=512) splits=32;
    else if(ctx<=4096) splits=(ctx+127)/128;
    else splits=(ctx+1023)/1024;
    if(splits>128)splits=128;
    if(splits>ctx)splits=ctx;
    if(splits == 1) {
      gqa_pair_complete<<<8,256,gqa_shared_detail::shared_bytes,stream>>>(
        fptr(s[4]),bfptr(k[l]),bfptr(v[l]),fptr(s[7]),ctx,maxSeq,splits,gqa_shared_detail::shared_bytes);
    } else {
    gqa_shared_attention<<<8*splits,256,gqa_shared_detail::shared_bytes,stream>>>(
        fptr(s[4]),bfptr(k[l]),bfptr(v[l]),fptr(s[10]),fptr(s[11]),fptr(s[12]),
        ctx,maxSeq,splits,gqa_shared_detail::shared_bytes);
    gqa_shared_merge<<<16,128,0,stream>>>(fptr(s[10]),fptr(s[11]),fptr(s[12]),
        fptr(s[7]),ctx,splits);

    }
    o_kernel<<<128,256,0,stream>>>(fptr(s[7]),bfptr(w[l*11+6]),input,(l==0)?entry_noise:nullptr,fptr(s[8]));
    norm_kernel<<<1,256,0,stream>>>(fptr(s[8]),bfptr(w[l*11+7]),fptr(s[3]));
    gateup_kernel<<<384,256,0,stream>>>(fptr(s[3]),bfptr(w[l*11+8]),bfptr(w[l*11+9]),fptr(s[9]));
    down_kernel<<<128,256,0,stream>>>(fptr(s[9]),bfptr(w[l*11+10]),fptr(s[8]),output);
    // `input` is the prior layer BF16 state, not a final caller output scratch.
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(outputs[3]==bfptr(previous),"four even layers return caller output");
}
}
// R16 raw graph construction. All these kernels and their call order are the
// same as step() above. The object owns graph arguments; graphs run on the
// caller's current PyTorch stream and consume the caller's actual K/V storage.
struct KVRef { size_t node, arg, layer; bool value; };

struct NodeCall {
  cudaKernelNodeParams params{};
  std::shared_ptr<void> arguments;
  std::vector<void *> pointers;
  cudaGraphNode_t node = nullptr;
};

struct SequenceGraph {
  cudaGraphExec_t exec = nullptr;
  bool uploaded = false;
  cudaGraph_t source_graph = nullptr;
  std::vector<NodeCall> nodes;
  std::vector<KVRef> refs;
  int64_t start_pos, steps, max_seq;
  explicit SequenceGraph(int64_t p,int64_t n,int64_t m):start_pos(p),steps(n),max_seq(m) {
    nodes.reserve(static_cast<size_t>(n)*32);
    refs.reserve(static_cast<size_t>(n)*12);
  }
  ~SequenceGraph() {
    if (exec) cudaGraphExecDestroy(exec); // Normal destructor must not throw.
    if (source_graph) cudaGraphDestroy(source_graph);
  }
  SequenceGraph(const SequenceGraph&) = delete;
  SequenceGraph& operator=(const SequenceGraph&) = delete;

  template<class... Args>
  void add(void *func, unsigned grid, unsigned block, unsigned shared,
           cudaGraph_t graph, cudaGraphNode_t previous,
           const std::vector<KVRef>& kv_args, Args... args) {
    using Packet = std::tuple<Args...>;
    auto packet = std::make_shared<Packet>(args...);
    std::vector<void *> pointers;
    pointers.reserve(sizeof...(Args));
    std::apply([&](auto&... item) { (pointers.push_back(static_cast<void *>(&item)), ...); }, *packet);
    nodes.emplace_back();
    NodeCall &call = nodes.back();
    call.arguments = std::move(packet);
    call.pointers = std::move(pointers);
    call.params.func = func;
    call.params.gridDim = dim3(grid,1,1);
    call.params.blockDim = dim3(block,1,1);
    call.params.sharedMemBytes = shared;
    call.params.kernelParams = call.pointers.data();
    call.params.extra = nullptr;
    for (KVRef ref : kv_args) {
      ref.node = nodes.size()-1;
      TORCH_CHECK(ref.arg<call.pointers.size(),"K/V argument index");

      refs.push_back(ref);
    }
    const size_t count = previous ? 1 : 0;
    check_graph(cudaGraphAddKernelNode(&call.node, graph,
        previous ? &previous : nullptr, count, &call.params), "add kernel node");
  }

  void instantiate(cudaGraph_t graph){
    check_graph(cudaGraphInstantiate(&exec,graph,cudaGraphInstantiateFlagDeviceLaunch),"instantiate direct-node-update-enabled");
    source_graph = graph;

  }
  void apply(const std::vector<torch::Tensor>& k,const std::vector<torch::Tensor>& v) {
    if (!uploaded) {
      check_graph(cudaGraphUpload(exec,c10::cuda::getCurrentCUDAStream().stream()),"graph upload");
      uploaded = true;
    }
    // Each patch references stable argument storage generated by add().
    for (const KVRef& ref : refs) {
      TORCH_CHECK(ref.node<nodes.size() && ref.layer<4,"graph ref index");
      const bf *replacement = bfptr(ref.value ? v[ref.layer] : k[ref.layer]);
      void *address = nodes[ref.node].pointers[ref.arg];
      *static_cast<const bf **>(address) = replacement;
    }
    size_t previous = refs.size();
    for (const KVRef& ref : refs) {
      auto status = cudaGraphExecKernelNodeSetParams(exec,nodes[ref.node].node,
          &nodes[ref.node].params);
      TORCH_CHECK(status == cudaSuccess,"direct update node=",ref.node," arg=",ref.arg," countdown=",previous," error=",cudaGetLastError());
      --previous;
    }
  }
};

// Use argument index to specify K or V in qk_rope (7/8),
// pair-complete (1/2), or shared-attention (1/2) parameter packs.
std::vector<KVRef> kv_rope(int layer) {
  return {{0,7,static_cast<size_t>(layer),false},{0,8,static_cast<size_t>(layer),true}};
}
std::vector<KVRef> kv_attention(int layer) {
  return {{0,1,static_cast<size_t>(layer),false},{0,2,static_cast<size_t>(layer),true}};
}

void validate_tensors(const std::vector<torch::Tensor>& w,const std::vector<torch::Tensor>& s,
                      const torch::Tensor& previous,const torch::Tensor& noises,
                      const std::vector<torch::Tensor>& k,const std::vector<torch::Tensor>& v,
                      const torch::Tensor& co,const torch::Tensor& si,
                      int64_t position,int64_t nsteps,int64_t maxSeq) {
  TORCH_CHECK(w.size()==44 && s.size()==13 && k.size()==4 && v.size()==4,"descriptor size");
  TORCH_CHECK(position>=0 && nsteps>=0 && maxSeq>0 && position+nsteps<=maxSeq,"sequence range");
  const int sizes[13]={1024,1024,1024,1024,2048,1024,1024,2048,1024,3072,262144,2048,2048};
  const int device=previous.device().index();
  for(int i=0;i<13;++i) {
    TORCH_CHECK(s[i].is_cuda() && s[i].is_contiguous() && s[i].numel()==sizes[i],"scratch ",i," shape/layout");
    TORCH_CHECK(s[i].scalar_type()==((i==1||i==2)?torch::kBFloat16:torch::kFloat32),"scratch ",i," dtype");
    TORCH_CHECK(s[i].device().index()==device,"scratch device");
  }
  for(auto const &t:w) TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16 && t.device().index()==device,"weights");
  TORCH_CHECK(previous.is_cuda() && previous.is_contiguous() && previous.scalar_type()==torch::kBFloat16 && previous.numel()==H,"previous");
  TORCH_CHECK(noises.is_cuda() && noises.is_contiguous() && noises.scalar_type()==torch::kBFloat16 && noises.dim()==2 && noises.size(1)==H && noises.size(0)>=nsteps,"noise slots");
  for(int i=0;i<4;++i)for(auto const &t:{k[i],v[i]}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16 && t.device().index()==device && t.numel()==NUM_KV_G*maxSeq*D,"caller cache");
  }
  for(auto const &t:{co,si}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kFloat32 && t.device().index()==device && t.numel()==maxSeq*64,"rope table");
  }
  TORCH_CHECK(previous.data_ptr()!=s[0].data_ptr() && previous.data_ptr()!=s[1].data_ptr(),"persistent hidden must not alias scratch");
}

std::shared_ptr<SequenceGraph> sequence_create(
    std::vector<torch::Tensor> w,std::vector<torch::Tensor> s,
    torch::Tensor previous,torch::Tensor noises,
    std::vector<torch::Tensor> k,std::vector<torch::Tensor> v,
    torch::Tensor co,torch::Tensor si,
    int64_t start,int64_t nsteps,int64_t maxSeq) {
  validate_tensors(w,s,previous,noises,k,v,co,si,start,nsteps,maxSeq);
  TORCH_CHECK(nsteps>0,"create requires positive nsteps");
  auto state=std::make_shared<SequenceGraph>(start,nsteps,maxSeq);
  cudaGraph_t graph=nullptr;
  check_graph(cudaGraphCreate(&graph,0),"create");
  // The CPU tensor arguments remain owned by Python for the entire graph life.
  bf *step_hidden=bfptr(previous);
  const bf *entry_hidden=bfptr(previous);
  for(int64_t t=0;t<nsteps;++t) {
    const bf *entry_noise=bfptr(noises)+t*H;
    const int position=static_cast<int>(start+t),ctx=position+1,ms=static_cast<int>(maxSeq);
    bf *outputs[4]={bfptr(s[1]),bfptr(s[2]),bfptr(s[1]),step_hidden};
    bf *token_output=outputs[3];
    for(int l=0;l<4;++l) {
      const bf *input=(l==0)?entry_hidden:outputs[l-1];
      bf *output=outputs[l];
      const int sms=gqa_shared_detail::shared_bytes;
      int splits;
      if(ctx<=512)splits=32;
      else if(ctx<=4096)splits=(ctx+127)/128;
      else splits=(ctx+1023)/1024;
      if(splits>128)splits=128;
      if(splits>ctx)splits=ctx;
      auto &nodes=state->nodes;
      #define ADD(FUNC,GRID,BLOCK,SHARED,KVS,...) do { \
        const cudaGraphNode_t prior=nodes.empty()?nullptr:nodes.back().node; \
        state->add(reinterpret_cast<void *>(&FUNC),GRID,BLOCK,SHARED,graph,prior,KVS,__VA_ARGS__); \
      } while(false)
      ADD(input_norm_kernel,1,256,0,{},input,(l==0)?entry_noise:nullptr,bfptr(w[l*11]),fptr(s[3]));
      ADD(qkv_kernel,512,256,0,{},fptr(s[3]),bfptr(w[l*11+1]),bfptr(w[l*11+2]),bfptr(w[l*11+3]),fptr(s[4]),fptr(s[5]),fptr(s[6]));
      ADD(qk_rope_cache_kernel,3,256,0,kv_rope(l),fptr(s[4]),fptr(s[5]),fptr(s[6]),bfptr(w[l*11+4]),bfptr(w[l*11+5]),fptr(co),fptr(si),bfptr(k[l]),bfptr(v[l]),position,ms);
      if(splits==1) {
        ADD(gqa_pair_complete,8,256,sms,kv_attention(l),fptr(s[4]),bfptr(k[l]),bfptr(v[l]),fptr(s[7]),ctx,ms,splits,sms);
      } else {
        ADD(gqa_shared_attention,8*splits,256,sms,kv_attention(l),fptr(s[4]),bfptr(k[l]),bfptr(v[l]),fptr(s[10]),fptr(s[11]),fptr(s[12]),ctx,ms,splits,sms);
        ADD(gqa_shared_merge,16,128,0,{},fptr(s[10]),fptr(s[11]),fptr(s[12]),fptr(s[7]),ctx,splits);
      }
      ADD(o_kernel,128,256,0,{},fptr(s[7]),bfptr(w[l*11+6]),input,(l==0)?entry_noise:nullptr,fptr(s[8]));
      ADD(norm_kernel,1,256,0,{},fptr(s[8]),bfptr(w[l*11+7]),fptr(s[3]));

      ADD(gateup_kernel,384,256,0,{},fptr(s[3]),bfptr(w[l*11+8]),bfptr(w[l*11+9]),fptr(s[9]));
      ADD(down_kernel,128,256,0,{},fptr(s[9]),bfptr(w[l*11+10]),fptr(s[8]),output);
      #undef ADD
    }
    TORCH_CHECK(token_output==step_hidden,"four even layers must return persistent hidden");
  }
  state->instantiate(graph);
  C10_CUDA_CHECK(cudaGetLastError());
  return state;
}

void sequence_update(std::shared_ptr<SequenceGraph> state,
                    std::vector<torch::Tensor> k,std::vector<torch::Tensor> v,
                    int64_t start,int64_t steps,int64_t maxSeq) {
  TORCH_CHECK(state && state->start_pos==start && state->steps==steps && state->max_seq==maxSeq,"graph identity mismatch");
  TORCH_CHECK(k.size()==4 && v.size()==4,"cache descriptor");
  const int device=c10::cuda::current_device();
  for(size_t i=0;i<4;++i)for(auto const &t:{k[i],v[i]}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16 && t.device().index()==device && t.numel()==NUM_KV_G*maxSeq*D,"caller cache");
  }
  state->apply(k,v);
  auto stream=c10::cuda::getCurrentCUDAStream().stream();
  check_graph(cudaGraphLaunch(state->exec,stream),"launch");
  C10_CUDA_CHECK(cudaGetLastError());
}

std::vector<int64_t> sequence_stats(std::shared_ptr<SequenceGraph> state) {
  TORCH_CHECK(state,"graph missing");
  return {static_cast<int64_t>(state->nodes.size()),static_cast<int64_t>(state->refs.size()),state->start_pos,state->steps,state->max_seq};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  pybind11::class_<SequenceGraph,std::shared_ptr<SequenceGraph>>(m,"SequenceGraph");
  m.def("step",&step,"Four non-cooperative decode layers");
  m.def("sequence_create",&sequence_create,"Build typed-argument raw CUDA node graph");
  m.def("sequence_update",&sequence_update,"Patch caller K/V and launch graph");
  m.def("sequence_stats",&sequence_stats,"Graph node and cache reference counts");
}


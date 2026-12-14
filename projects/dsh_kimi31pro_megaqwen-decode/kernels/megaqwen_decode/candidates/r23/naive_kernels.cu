// Independent implementation for the public MegaQwen Decode problem.
// Four static Qwen-geometry decode layers; no grid-wide barriers.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace {
constexpr int H=1024, I=3072, NQ=16, D=128, W=8;
constexpr int NORM_THREADS=128, NORM_W=NORM_THREADS/32;
static_assert(NORM_W==4 && H%(NORM_THREADS*8)==0,"four-warp RMS reduction");
constexpr float EPS=1e-6f, AS=0.08838834764831845f;
using bf=__nv_bfloat16;
__device__ __forceinline__ float f(bf x) {return __bfloat162float(x);}
__device__ __forceinline__ float rsum(float x) {
#pragma unroll
  for(int o=16;o;o>>=1) x+=__shfl_xor_sync(0xffffffffu,x,o);
  return x;
}
template<int N>
__device__ __forceinline__ float dot_fixed(const bf *row,const float *x,int lane) {
  float sum=0;
#pragma unroll
  for(int j=lane*8;j<N;j+=256) {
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
  float x[8];
  __shared__ float red[NORM_W];
  float sum=0;
#pragma unroll
  for(int j=0;j<8;++j){
    int tile=j>>2,k=j&3;
    int i=threadIdx.x*4+tile*(NORM_THREADS*4)+k;
    x[j]=(noise!=nullptr)?f(__float2bfloat16(.5f*f(previous[i])+.5f*f(noise[i]))):f(previous[i]);
    sum+=x[j]*x[j];
  }
  // Two parent four-dimension tiles per thread; four initialized warp slots.
  sum=rsum(sum);
  if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sum;
  __syncthreads();
  if(threadIdx.x<32){
    float s=threadIdx.x<NORM_W?red[threadIdx.x]:0;s=rsum(s);
    if(threadIdx.x==0)red[0]=rsqrtf(s/float(H)+EPS);
  }
  __syncthreads();
  const float inv=red[0];
#pragma unroll
  for(int j=0;j<8;++j){
    int tile=j>>2,k=j&3;
    int i=threadIdx.x*4+tile*(NORM_THREADS*4)+k;
    norm[i]=x[j]*inv*f(w[i]);
  }
}
__global__ void norm_kernel(const float *x,const bf *w,float *norm) {
  __shared__ float red[NORM_W];
  float sum=0;
#pragma unroll
  for(int j=0;j<8;++j){int i=threadIdx.x*8+j;float z=x[i];sum+=z*z;}
  sum=rsum(sum);
  if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sum;
  __syncthreads();
  if(threadIdx.x<32){
    float s=threadIdx.x<NORM_W?red[threadIdx.x]:0;s=rsum(s);
    if(threadIdx.x==0)red[0]=rsqrtf(s/float(H)+EPS);
  }
  __syncthreads();
#pragma unroll
  for(int j=0;j<8;++j){int i=threadIdx.x*8+j;norm[i]=x[i]*red[0]*f(w[i]);}
}
__global__ void qkv_kernel(const float *x,const bf *q,const bf *k,const bf *v,float *qo,float *ko,float *vo) {
  int pair=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(pair>=2048)return;
  int r0=pair*2,r1=r0+1;
  const bf *w0=r0<2048?q+r0*H:(r0<3072?k+(r0-2048)*H:v+(r0-3072)*H);
  const bf *w1=r1<2048?q+r1*H:(r1<3072?k+(r1-2048)*H:v+(r1-3072)*H);
  float s0=0,s1=0;
#pragma unroll
  for(int j=lane*8;j<1024;j+=256) {
    uint4 u0=__ldg(reinterpret_cast<const uint4*>(w0+j));
    uint4 u1=__ldg(reinterpret_cast<const uint4*>(w1+j));
    const bf *wa0=reinterpret_cast<const bf*>(&u0),*wa1=reinterpret_cast<const bf*>(&u1);
    const float4 a=*reinterpret_cast<const float4*>(x+j);
    const float4 b=*reinterpret_cast<const float4*>(x+j+4);
    const float wf0[8]={f(wa0[0]),f(wa0[1]),f(wa0[2]),f(wa0[3]),f(wa0[4]),f(wa0[5]),f(wa0[6]),f(wa0[7])};
    const float wf1[8]={f(wa1[0]),f(wa1[1]),f(wa1[2]),f(wa1[3]),f(wa1[4]),f(wa1[5]),f(wa1[6]),f(wa1[7])};
    s0+=wf0[0]*a.x+wf0[1]*a.y+wf0[2]*a.z+wf0[3]*a.w+wf0[4]*b.x+wf0[5]*b.y+wf0[6]*b.z+wf0[7]*b.w;
    s1+=wf1[0]*a.x+wf1[1]*a.y+wf1[2]*a.z+wf1[3]*a.w+wf1[4]*b.x+wf1[5]*b.y+wf1[6]*b.z+wf1[7]*b.w;
  }
  s0=rsum(s0);
  s1=rsum(s1);
  if(lane==0){
    if(r0<2048)qo[r0]=s0;else if(r0<3072)ko[r0-2048]=s0;else vo[r0-3072]=s0;
    if(r1<2048)qo[r1]=s1;else if(r1<3072)ko[r1-2048]=s1;else vo[r1-3072]=s1;
  }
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
    float s=dot_fixed<2048>(w+row*NQ*D,x,lane);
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
  if(row>=I)return;
  const bf *grow=g+row*H;
  const bf *urow=u+row*H;
  float gate_sum=0.0f;
  float up_sum=0.0f;
#pragma unroll
  for(int j=lane*8;j<H;j+=256) {
    const uint4 gu=__ldg(reinterpret_cast<const uint4*>(grow+j));
    const uint4 uu=__ldg(reinterpret_cast<const uint4*>(urow+j));
    const bf *gw=reinterpret_cast<const bf*>(&gu);
    const bf *uw=reinterpret_cast<const bf*>(&uu);
    const float4 a=*reinterpret_cast<const float4*>(x+j);
    const float4 b=*reinterpret_cast<const float4*>(x+j+4);
    const float gvals[8]={f(gw[0]),f(gw[1]),f(gw[2]),f(gw[3]),f(gw[4]),f(gw[5]),f(gw[6]),f(gw[7])};
    const float uvals[8]={f(uw[0]),f(uw[1]),f(uw[2]),f(uw[3]),f(uw[4]),f(uw[5]),f(uw[6]),f(uw[7])};
    gate_sum+=gvals[0]*a.x+gvals[1]*a.y+gvals[2]*a.z+gvals[3]*a.w+gvals[4]*b.x+gvals[5]*b.y+gvals[6]*b.z+gvals[7]*b.w;
    up_sum+=uvals[0]*a.x+uvals[1]*a.y+uvals[2]*a.z+uvals[3]*a.w+uvals[4]*b.x+uvals[5]*b.y+uvals[6]*b.z+uvals[7]*b.w;
  }
#pragma unroll
  for(int offset=16;offset;offset>>=1) {
    gate_sum+=__shfl_xor_sync(0xffffffffu,gate_sum,offset);
    up_sum+=__shfl_xor_sync(0xffffffffu,up_sum,offset);
  }
  if(lane==0)out[row]=(gate_sum/(1.f+expf(-gate_sum)))*up_sum;
}
__global__ void down_kernel(const float *x,const bf *w,const float *res,bf *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<H){float s=dot_fixed<3072>(w+row*I,x,lane);if(lane==0)out[row]=__float2bfloat16(res[row]+s);}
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
  const int lane = d & 31;
  const int active_splits = splits < len ? splits : len;
  extern __shared__ float merge_scale[];
  __shared__ float merge_denominator;
  if (d < 32) {
    float local_m = -INFINITY;
    for (int s = lane; s < active_splits; s += 32)
      local_m = fmaxf(local_m, ms[static_cast<long long>(s) * NQ_GQA + head]);
    float global_m = local_m;
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
      global_m = fmaxf(global_m, __shfl_xor_sync(0xffffffffu, global_m, offset));
    for (int base = 0; base < active_splits; base += 32) {
      const int s = base + lane;
      float scale = 0.0f;
      float contribution = 0.0f;
      if (s < active_splits) {
        const long long row = static_cast<long long>(s) * NQ_GQA + head;
        const float m = ms[row];
        if (m > -INFINITY) {
          scale = expf(m - global_m);
          contribution = ls[row] * scale;
        }
      }
      merge_scale[s] = scale;
      float total = contribution;
#pragma unroll
      for (int offset = 16; offset; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
      if (lane == 0) {
        if (base == 0) merge_denominator = total;
        else merge_denominator += total;
      }
    }
  }
  __syncthreads();
  if (d < D_GQA) {
    float sum = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
      const long long row = static_cast<long long>(s) * NQ_GQA + head;
      sum += part[row * D_GQA + d] * merge_scale[s];
    }
    out[head * D_GQA + d] = sum / merge_denominator;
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
    input_norm_kernel<<<1,NORM_THREADS,0,stream>>>(input,(l==0)?entry_noise:nullptr,bfptr(w[l*11]),fptr(s[3]));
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
    gqa_shared_merge<<<16,128,128*sizeof(float),stream>>>(fptr(s[10]),fptr(s[11]),fptr(s[12]),
        fptr(s[7]),ctx,splits);

    }
    o_kernel<<<128,256,0,stream>>>(fptr(s[7]),bfptr(w[l*11+6]),input,(l==0)?entry_noise:nullptr,fptr(s[8]));
    norm_kernel<<<1,NORM_THREADS,0,stream>>>(fptr(s[8]),bfptr(w[l*11+7]),fptr(s[3]));
    gateup_kernel<<<384,256,0,stream>>>(fptr(s[3]),bfptr(w[l*11+8]),bfptr(w[l*11+9]),fptr(s[9]));
    down_kernel<<<128,256,0,stream>>>(fptr(s[9]),bfptr(w[l*11+10]),fptr(s[8]),output);
    // `input` is the prior layer BF16 state, not a final caller output scratch.
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(outputs[3]==bfptr(previous),"four even layers return caller output");
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("step",&step,"Four non-cooperative decode layers");}


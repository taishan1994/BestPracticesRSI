#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cstdint>
#include "packed_bf16_math.cuh"
#include "packed_mma_math.cuh"
#include "grid_span.cuh"
#ifdef KLD_INT4_MOE
#include "packed_int4_math.cuh"
#endif

namespace kld_moe {
using BF = __nv_bfloat16;
namespace cg = cooperative_groups;
constexpr int kHidden = 2304, kIntermediate = 1024, kExperts = 64, kSlots = 9;
constexpr int kBlock = 256;

struct Weights {
  const unsigned char* packed;
  const BF* scales;
  const BF* zeros;
};
struct MoeArgs {
  const BF* input;
  const BF* router;
  Weights gate_up;
  Weights down;
  int* ids;
  float* route_weights;
  float* partials;
  BF* activation;
  BF* output;
};

#ifdef KLD_MOE_EARLY_SHARED_GATE
#if !defined(KLD_PARALLEL_ROUTER) || !defined(KLD_CTA_LOCAL_TOP8) || \
    !defined(KLD_MOE_WEIGHTS_AS_A) || defined(KLD_MOE_ACTIVATION)
#error "Early shared gate/up requires separate router scratch and split-K weight-row MMA"
#endif
enum class ExpertRange { all, routed, shared_before_route };

template <int K, int N, bool Down, ExpertRange Range = ExpertRange::all>
__device__ void routed_mma_rows(const MoeArgs& a, Weights w);
#endif

__device__ void select_routes(const MoeArgs& a, float* logits) {
    float normalizer = 0, peak = 0;
    for (int slot = 0; slot < kSlots - 1; ++slot) {
      int id = 0;
      for (int e = 1; e < kExperts; ++e) if (logits[e] > logits[id]) id = e;
      if (slot == 0) peak = logits[id];
      const float weight = expf(logits[id] - peak);
      a.ids[slot] = id;
      a.route_weights[slot] = weight;
      normalizer += weight;
      logits[id] = -CUDART_INF_F;
    }
    for (int slot = 0; slot < kSlots - 1; ++slot)
      a.route_weights[slot] *= 2.446f / normalizer;
    a.ids[kSlots - 1] = kExperts;
    a.route_weights[kSlots - 1] = 1.0f;
}

#ifdef KLD_PARALLEL_ROUTER
#if defined(KLD_BITONIC_TOP8) || defined(KLD_REDUX_TOP8)
__device__ __forceinline__ unsigned route_sort_key(float score, unsigned id) {
  // The router rounds to BF16. The low 16 bits can carry a tie-break key.
  const unsigned bits = score == 0 ? 0 : __float_as_uint(score);
  const unsigned order = bits ^ (bits & 0x80000000u ? 0xffffffffu : 0x80000000u);
  return (order & 0xffff0000u) | (63u-id);
}
#endif

#ifdef KLD_REDUX_TOP8
__device__ __forceinline__ float route_score_from_key(unsigned key) {
  const unsigned order = key & 0xffff0000u;
  const unsigned bits = order & 0x80000000u ? order ^ 0x80000000u
                                            : (~order & 0xffff0000u);
  return __uint_as_float(bits);
}

__device__ void select_routes_redux(const MoeArgs& a, const float* logits) {
  const unsigned lane = threadIdx.x;
  unsigned left = route_sort_key(logits[lane],lane);
  unsigned right = route_sort_key(logits[lane+32],lane+32);
#ifdef KLD_REDUX_PARALLEL_WEIGHTS
  unsigned chosen_key = 0, peak_key = 0;
  #pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const unsigned winner = __reduce_max_sync(0xffffffff,max(left,right));
    if (slot == 0) peak_key = winner;
    if (int(lane) == slot) chosen_key = winner;
    if (left == winner) left = 0;
    if (right == winner) right = 0;
  }
  const int selected = 63-int(chosen_key & 63u);
  const float chosen_weight = lane < 8
      ? expf(route_score_from_key(chosen_key)-route_score_from_key(peak_key)) : 0;
  float total = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) total += __shfl_sync(0xffffffff,chosen_weight,i);
#else
  int selected = 0;
  float total = 0, chosen_weight = 0, peak = 0;
  #pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const unsigned winner = __reduce_max_sync(0xffffffff,max(left,right));
    const float score = route_score_from_key(winner);
    if (slot == 0) peak = score;
    const float weight = expf(score-peak);
    total += weight;
    if (int(lane) == slot) {
      selected = 63-int(winner & 63u);
      chosen_weight = weight;
    }
    if (left == winner) left = 0;
    if (right == winner) right = 0;
  }
#endif
  if (lane < 8) {
    a.ids[lane] = selected;
    a.route_weights[lane] = chosen_weight*(2.446f/total);
  }
  if (lane == 0) {
    a.ids[8] = kExperts;
    a.route_weights[8] = 1.0f;
  }
}
#endif

#ifdef KLD_BITONIC_TOP8
template <int Width, int Distance>
__device__ __forceinline__ void bitonic_routes(unsigned& left, unsigned& right, unsigned lane) {
  unsigned left_peer, right_peer;
  if constexpr (Distance == 32) {
    left_peer = right;
    right_peer = left;
  } else {
    left_peer = __shfl_xor_sync(0xffffffff,left,Distance);
    right_peer = __shfl_xor_sync(0xffffffff,right,Distance);
  }
  const bool left_max = ((lane & Width) == 0) == ((lane & Distance) == 0);
  const unsigned right_index = lane+32;
  const bool right_max = ((right_index & Width) == 0) == ((right_index & Distance) == 0);
  left = left_max ? max(left,left_peer) : min(left,left_peer);
  right = right_max ? max(right,right_peer) : min(right,right_peer);
  if constexpr (Distance > 1) {
    bitonic_routes<Width,Distance/2>(left,right,lane);
  } else if constexpr (Width < 64) {
    bitonic_routes<2*Width,Width>(left,right,lane);
  }
}

__device__ void select_routes_bitonic(const MoeArgs& a, const float* logits) {
  const unsigned lane = threadIdx.x;
  unsigned left = route_sort_key(logits[lane],lane);
  unsigned right = route_sort_key(logits[lane+32],lane+32);
  bitonic_routes<2,1>(left,right,lane);
  const int id = 63-int(left & 63u);
  const int peak_id = __shfl_sync(0xffffffff,id,0);
  float weight = 0;
  if (lane < 8) {
    weight = expf(logits[id]-logits[peak_id]);
    a.ids[lane] = id;
  }
  // Accumulate in the selection order used by the original router.
  float total = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) total += __shfl_sync(0xffffffff,weight,i);
  if (lane < 8) a.route_weights[lane] = weight*(2.446f/total);
  if (lane == 0) {
    a.ids[8] = kExperts;
    a.route_weights[8] = 1.0f;
  }
}
#endif

#ifdef KLD_WARP_TOP8
__device__ void select_routes_warp(const MoeArgs& a) {
  const int lane = threadIdx.x;
  float left = a.partials[lane], right = a.partials[lane+32];
  float total = 0, peak = 0;
  for (int slot = 0; slot < kSlots-1; ++slot) {
    int id = left >= right ? lane : lane+32;
    float score = fmaxf(left,right);
    for (int d = 16; d > 0; d /= 2) {
      const int other_id = __shfl_down_sync(0xffffffff,id,d);
      const float other_score = __shfl_down_sync(0xffffffff,score,d);
      if (other_score > score || (other_score == score && other_id < id)) {
        score = other_score;
        id = other_id;
      }
    }
    const int winner = __shfl_sync(0xffffffff,id,0);
    if (winner == lane) left = -CUDART_INF_F;
    if (winner == lane+32) right = -CUDART_INF_F;
    if (lane == 0) {
      if (slot == 0) peak = score;
      const float w = expf(score-peak);
      a.ids[slot] = winner;
      a.route_weights[slot] = w;
      total += w;
    }
  }
  if (lane == 0) {
    for (int slot = 0; slot < kSlots-1; ++slot) a.route_weights[slot] *= 2.446f/total;
    a.ids[kSlots-1] = kExperts;
    a.route_weights[kSlots-1] = 1;
  }
}
#endif

#ifdef KLD_MOE_EARLY_SHARED_GATE
template <bool EarlyShared>
#endif
__device__ void route(MoeArgs& a, unsigned long long* trace, int mark) {
#ifdef KLD_CTA_LOCAL_TOP8
  // The output buffer is idle until after the down projection.
  static_assert(kHidden*sizeof(BF) >= kExperts*sizeof(float));
  auto* logits = reinterpret_cast<float*>(a.output);
#else
  auto* logits = a.partials;
#endif
  const int expert = blockIdx.x;
  if (expert < kExperts) {
    __shared__ float partial[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#ifdef KLD_ROUTER_VECTOR_PAIRS
    static_assert(kBlock == 256 && kHidden % kBlock == 0);
    if (threadIdx.x < kBlock / 2) {
      const auto* input = reinterpret_cast<const __nv_bfloat162*>(a.input);
      const auto* router = reinterpret_cast<const __nv_bfloat162*>(a.router + expert * kHidden);
      float even = 0, odd = 0;
      #pragma unroll
      for (int i = threadIdx.x; i < kHidden / 2; i += kBlock / 2) {
        const float2 x = __bfloat1622float2(input[i]);
        const float2 w = __bfloat1622float2(router[i]);
        even = fmaf(x.x, w.x, even);
        odd = fmaf(x.y, w.y, odd);
      }
      // Each half warp reconstructs one original 32-lane reduction tree.
      #pragma unroll
      for (int offset = 8; offset > 0; offset /= 2) {
        even += __shfl_down_sync(0xffffffff, even, offset, 16);
        odd += __shfl_down_sync(0xffffffff, odd, offset, 16);
      }
      if (lane % 16 == 0) partial[2 * warp + lane / 16] = even + odd;
    }
#else
    float sum = 0;
#ifdef KLD_ROUTER_UNROLL_DOT
    #pragma unroll
    for (int i = threadIdx.x; i < kHidden; i += kBlock)
#else
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x)
#endif
      sum = fmaf(__bfloat162float(a.input[i]),__bfloat162float(a.router[expert*kHidden+i]),sum);
    for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (lane == 0) partial[warp] = sum;
#endif
    __syncthreads();
    if (threadIdx.x == 0) {
      float logit = 0;
      for (float value : partial) logit += value;
      logits[expert] = __bfloat162float(__float2bfloat16(logit));
    }
  }
#ifdef KLD_MOE_EARLY_SHARED_GATE
  else if constexpr (EarlyShared) {
    routed_mma_rows<kHidden, 2*kIntermediate, false, ExpertRange::shared_before_route>(a, a.gate_up);
  }
#endif
  kld_grid_sync(cg::this_grid(),trace,mark);
#if defined(KLD_CTA_LOCAL_TOP8)
  __shared__ int selected[kSlots];
  __shared__ float weights[kSlots];
  a.ids = selected;
  a.route_weights = weights;
#ifdef KLD_REDUX_TOP8
  if (threadIdx.x < 32) select_routes_redux(a,logits);
#else
  if (threadIdx.x < 32) select_routes_bitonic(a,logits);
#endif
#elif defined(KLD_BITONIC_TOP8)
  if (blockIdx.x == 0 && threadIdx.x < 32) select_routes_bitonic(a,logits);
#elif defined(KLD_REDUX_TOP8)
  if (blockIdx.x == 0 && threadIdx.x < 32) select_routes_redux(a,logits);
#elif defined(KLD_WARP_TOP8)
  if (blockIdx.x == 0 && threadIdx.x < 32) select_routes_warp(a);
#else
  if (blockIdx.x == 0) {
    __shared__ float logits[kExperts];
    if (threadIdx.x < kExperts) logits[threadIdx.x] = a.partials[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) select_routes(a,logits);
  }
#endif
}
#else
__device__ void route(const MoeArgs& a, unsigned long long*, int) {
  if (blockIdx.x != 0) return;
  __shared__ float logits[kExperts];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  for (int e = warp; e < kExperts; e += kBlock / 32) {
    float logit = 0;
    for (int i = lane; i < kHidden; i += 32)
      logit = fmaf(__bfloat162float(a.input[i]), __bfloat162float(a.router[e*kHidden+i]), logit);
    for (int d = 16; d > 0; d /= 2) logit += __shfl_down_sync(0xffffffff, logit, d);
    if (lane == 0) logits[e] = __bfloat162float(__float2bfloat16(logit));
  }
  __syncthreads();
  if (threadIdx.x == 0) select_routes(a,logits);
}
#endif

template <int K, int N, bool Down, bool Affine>
__device__ void routed_partials(const MoeArgs& a, Weights w) {
  constexpr int splits = K / 256;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  for (int job = t / 32; job < kSlots * N * splits; job += gridDim.x * blockDim.x / 32) {
    const int split = job % splits;
    const int col = job / splits % N;
    const int slot = job / (N * splits);
    const int expert_col = a.ids[slot] * N + col;
    const int pair = split * 128 + lane * 4;
    const int metadata = expert_col * (K / 128) + pair / 64;
    const float scale = __bfloat162float(w.scales[metadata]);
    const float zero = __bfloat162float(w.zeros[metadata]);
    const int offset = expert_col * (K / 2) + pair;
    const auto packed = *reinterpret_cast<const uint32_t*>(w.packed + offset);
    const BF* input = Down ? a.activation + slot * K : a.input;
    float sum = 0, activation_sum = 0;
#ifdef KLD_BF16X2
    if constexpr (!Affine) sum = kld_dot8_bf16(packed,input+2*pair,zero,scale,sum);
    else {
#endif
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float quantized = float((packed >> (4*j)) & 15u);
      const float x = __bfloat162float(input[2*pair+j]);
      if constexpr (Affine) {
        activation_sum += x;
        sum = fmaf(quantized, x, sum);
      } else {
        const BF rounded = __float2bfloat16((quantized - zero) * scale);
        sum = fmaf(__bfloat162float(rounded), x, sum);
      }
    }
    if constexpr (Affine) sum = fmaf(-zero, activation_sum, sum) * scale;
#ifdef KLD_BF16X2
    }
#endif
    for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) a.partials[job] = sum;
  }
}

template <int K, int N, bool Down>
__device__ __forceinline__ float2 routed_mma_partial(
    const MoeArgs& a, Weights w, int slot, int tile, int split) {
  constexpr int tiles = N/8;
  const int lane = threadIdx.x % 32, column = lane/4, pair = lane%4;
  const int expert = a.ids[slot], packed_tile = expert*tiles+tile;
  const auto* input = reinterpret_cast<const uint32_t*>(Down ? a.activation+slot*K : a.input);
  float d0=0, d1=0, d2=0, d3=0;
#ifdef KLD_MMA_AFFINE
  float accum0=0, accum1=0;
#endif
  #pragma unroll
  for (int group = 0; group < 2; ++group) {
    const int qgroup = split*2+group;
#ifdef KLD_MMA_AFFINE
    const auto scale = __float2bfloat162_rn(1.0f);
    const auto bias = __float2bfloat162_rn(128.0f);
    const BF* input_bf = Down ? a.activation+slot*K : a.input;
    float input_sum=0;
    d0=d1=d2=d3=0;
#else
#ifdef KLD_TILE_MMA_PARAMETERS
    const int meta = (packed_tile*(K/128)+qgroup)*8+column;
    const auto scale = __nv_bfloat162(w.scales[meta],w.scales[meta]);
    const auto bias = __nv_bfloat162(w.zeros[meta],w.zeros[meta]);
#else
    const int meta = (expert*N+tile*8+column)*(K/128)+qgroup;
    const auto scale = __float2bfloat162_rn(__bfloat162float(w.scales[meta]));
    const auto bias = __float2bfloat162_rn(128.0f+__bfloat162float(w.zeros[meta]));
#endif
#endif
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int chunk = qgroup*8+k;
      const unsigned data = kld_weight_nibbles(w.packed+(packed_tile*(K/16)+chunk)*64,
                                              column,pair);
      const unsigned b0 = kld_dequant_pair(data&255u,bias,scale);
      const unsigned b1 = kld_dequant_pair(data>>8,bias,scale);
      const auto* x = input+chunk*8+pair;
      kld_mma_bf16(x[0],x[4],b0,b1,d0,d1,d2,d3);
#ifdef KLD_MMA_AFFINE
      const BF* x0 = input_bf+chunk*16+2*pair;
      input_sum += __bfloat162float(x0[0])+__bfloat162float(x0[1])
                 + __bfloat162float(x0[8])+__bfloat162float(x0[9]);
#endif
    }
#ifdef KLD_MMA_AFFINE
    for (int d = 2; d > 0; d /= 2) input_sum += __shfl_down_sync(0xffffffff,input_sum,d,4);
    const float correction = __shfl_sync(0xffffffff,input_sum,0);
    if (lane < 4) {
      const int meta = (expert*N+tile*8+2*lane)*(K/128)+qgroup;
      accum0 += fmaf(-__bfloat162float(w.zeros[meta]),correction,d0)
                * __bfloat162float(w.scales[meta]);
      accum1 += fmaf(-__bfloat162float(w.zeros[meta+K/128]),correction,d1)
                * __bfloat162float(w.scales[meta+K/128]);
    }
#endif
  }
#ifdef KLD_MMA_AFFINE
  return make_float2(accum0, accum1);
#else
  return make_float2(d0, d1);
#endif
}

template <int K, int N, bool Down>
__device__ void routed_mma(const MoeArgs& a, Weights w) {
  constexpr int splits = K/256, tiles = N/8;
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x % 32;
  for (int job = thread/32; job < kSlots*tiles*splits;
       job += gridDim.x*blockDim.x/32) {
    const int split = job%splits, tile = job/splits%tiles, slot = job/(splits*tiles);
    const float2 value = routed_mma_partial<K,N,Down>(a,w,slot,tile,split);
    if (lane < 4) {
      const int out = ((slot*N+tile*8+2*lane)*splits)+split;
      a.partials[out] = value.x;
      a.partials[out+splits] = value.y;
    }
  }
}

#ifdef KLD_MOE_ACTIVATION
__device__ void routed_gate_activation(const MoeArgs& a) {
#ifdef KLD_MOE_WEIGHTS_AS_A
  constexpr int rows = 16, splits = kHidden/kKldSplitK;
#else
  constexpr int rows = 8, splits = kHidden/256;
#endif
  constexpr int tiles = kIntermediate/rows;
  __shared__ float partials[2*splits][rows];
  const int lane = threadIdx.x % 32;
  for (int job = blockIdx.x; job < kSlots*tiles; job += gridDim.x) {
    const int tile = job%tiles, slot = job/tiles;
    for (int part = threadIdx.x/32; part < 2*splits; part += kBlock/32) {
      const int projection_tile = tile+(part/splits)*tiles;
#ifdef KLD_MOE_WEIGHTS_AS_A
      const auto value = kld_project_weight_rows(
          a.gate_up.packed,a.gate_up.scales,a.gate_up.zeros,
          reinterpret_cast<const unsigned*>(a.input),kHidden,
          a.ids[slot]*2*tiles+projection_tile,part%splits);
      if (lane % 4 == 0) {
        partials[part][lane/4] = value.x;
        partials[part][lane/4+8] = value.y;
      }
#else
      const float2 value = routed_mma_partial<kHidden,2*kIntermediate,false>(
          a,a.gate_up,slot,projection_tile,part%splits);
      if (lane < 4) {
        partials[part][2*lane] = value.x;
        partials[part][2*lane+1] = value.y;
      }
#endif
    }
    __syncthreads();
    if (threadIdx.x < rows) {
      const int col = threadIdx.x;
      float gate = 0, up = 0;
      for (int split = 0; split < splits; ++split) {
        gate += partials[split][col];
        up += partials[split+splits][col];
      }
      a.activation[slot*kIntermediate+tile*rows+col] =
          __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
    }
    __syncthreads();
  }
}
#endif

#ifdef KLD_INT4_MOE
__device__ inline KldInt4Group* moe_quantized(MoeArgs a) {
  constexpr int max_partials = kSlots*(2*kIntermediate)*(kHidden/256);
  return reinterpret_cast<KldInt4Group*>(a.partials+max_partials);
}

template <int K, int N, bool Down>
__device__ void routed_int4(const MoeArgs& a, Weights w) {
  constexpr int splits = K/256, tiles = N/8, groups = K/128;
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32;
  const auto* input = moe_quantized(a);
  const auto* weights = reinterpret_cast<const unsigned*>(w.packed);
  for (int job = thread/32; job < kSlots*tiles*splits; job += gridDim.x*blockDim.x/32) {
    const int split = job%splits, tile = job/splits%tiles, slot = job/(splits*tiles);
    const int expert_tile = a.ids[slot]*tiles+tile;
    const int input_slot = Down ? slot : 0;
    float2 sum = {};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int group = 2*split+i;
      const int index = expert_tile*groups+group;
      const auto value = kld_int4_project_group(input[input_slot*groups+group],
                                              weights+128*index,w.scales+8*index,w.zeros+8*index);
      sum.x += value.x;
      sum.y += value.y;
    }
    if (lane < 4) {
      const int out = ((slot*N+tile*8+2*lane)*splits)+split;
      a.partials[out] = sum.x;
      a.partials[out+splits] = sum.y;
    }
  }
}
#endif

#ifdef KLD_MOE_WEIGHTS_AS_A
#ifdef KLD_MOE_EARLY_SHARED_GATE
template <int K, int N, bool Down, ExpertRange Range>
#else
template <int K, int N, bool Down>
#endif
__device__ void routed_mma_rows(const MoeArgs& a, Weights w) {
  constexpr int splits = K/kKldSplitK, tiles = N/16;
#ifdef KLD_MOE_EARLY_SHARED_GATE
  constexpr bool early = Range == ExpertRange::shared_before_route;
  constexpr int slots = Range == ExpertRange::all ? kSlots : (early ? 1 : kSlots - 1);
  const int block = early ? int(blockIdx.x) - kExperts : int(blockIdx.x);
  const int blocks = early ? int(gridDim.x) - kExperts : int(gridDim.x);
  const int thread = block*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32, row = lane/4, pair = lane%4;
  for (int job = thread/32; job < slots*tiles*splits; job += blocks*blockDim.x/32) {
    const int split = job%splits, tile = job/splits%tiles;
    const int slot = early ? kSlots - 1 : job/(splits*tiles);
    const int expert = early ? kExperts : a.ids[slot];
#else
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32, row = lane/4, pair = lane%4;
  for (int job = thread/32; job < kSlots*tiles*splits; job += gridDim.x*blockDim.x/32) {
    const int split = job%splits, tile = job/splits%tiles, slot = job/(splits*tiles);
#endif
    const auto* x = reinterpret_cast<const unsigned*>(Down ? a.activation+slot*K : a.input);
    const auto value = kld_project_weight_rows(w.packed,w.scales,w.zeros,x,K,
#ifdef KLD_MOE_EARLY_SHARED_GATE
                                              expert*tiles+tile,split,slot==kSlots-1);
#else
                                              a.ids[slot]*tiles+tile,split,slot==kSlots-1);
#endif
    if (pair == 0) {
#ifdef KLD_MOE_GATE_SPLIT_MAJOR
      if constexpr (!Down) {
        const int out = (split*kSlots+slot)*N+tile*16+row;
        a.partials[out] = value.x;
        a.partials[out+8] = value.y;
      } else
#endif
      {
      const int out = ((slot*N+tile*16+row)*splits)+split;
      a.partials[out] = value.x;
      a.partials[out+8*splits] = value.y;
      }
    }
  }
}
#endif

#ifdef KLD_MOE_DOWN_CTA_REDUCE
#ifndef KLD_MOE_WEIGHTS_AS_A
#error "MoE down CTA reduction requires weight-row MMA"
#endif
__device__ void routed_down_cta(const MoeArgs& a) {
  constexpr int splits = kIntermediate/kKldSplitK, rows = 16;
  static_assert(splits == 4 && kBlock == 256);
  constexpr int tiles = kHidden/rows, jobs = kSlots*tiles, groups = kBlock/32/splits;
  const int warp = threadIdx.x/32, lane = threadIdx.x%32;
  const int group = warp/splits, split = warp%splits;
  __shared__ float tile_partials[groups][splits][rows];
  for (int first = blockIdx.x*groups; first < jobs; first += gridDim.x*groups) {
    const int job = first+group;
    if (job < jobs) {
      const int slot = job/tiles, tile = job%tiles;
      const auto* input = reinterpret_cast<const unsigned*>(a.activation+slot*kIntermediate);
      const auto value = kld_project_weight_rows(a.down.packed,a.down.scales,a.down.zeros,input,
                                                kIntermediate,a.ids[slot]*tiles+tile,split,slot==kSlots-1);
      if (lane%4 == 0) {
        tile_partials[group][split][lane/4] = value.x;
        tile_partials[group][split][lane/4+8] = value.y;
      }
    }
    __syncthreads();
    const int output_job = first+threadIdx.x/rows;
    if (threadIdx.x < groups*rows && output_job < jobs) {
      const int col = threadIdx.x%rows;
      float value = 0;
      #pragma unroll
      for (int part = 0; part < splits; ++part)
        value += tile_partials[threadIdx.x/rows][part][col];
      a.partials[output_job*rows+col] = value;
    }
    __syncthreads();
  }
}
#endif

template <int K, int N, bool Down, bool Affine>
__device__ void project(const MoeArgs& a, Weights w) {
#if defined(KLD_INT4_MOE)
  if constexpr (!Affine) {
    routed_int4<K,N,Down>(a,w);
  } else
#elif defined(KLD_MOE_WEIGHTS_AS_A)
  if constexpr (!Affine) {
    routed_mma_rows<K,N,Down>(a,w);
  } else
#elif defined(KLD_MOE_MMA)
  // Affine uses the scalar weight layout in the standalone microbenchmark.
  if constexpr (!Affine) {
    routed_mma<K,N,Down>(a,w);
  } else
#endif
  {
    routed_partials<K,N,Down,Affine>(a,w);
  }
}

template <bool Affine, bool Residual = false>
__device__ void moe(MoeArgs a, unsigned long long* trace = nullptr, int base = 0,
                    const BF* residual = nullptr, int mark = 0) {
  constexpr int split_k = Affine ? 256 : kKldSplitK;
  const auto grid = cg::this_grid();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
#ifdef KLD_MOE_EARLY_SHARED_GATE
  constexpr bool early_shared = !Affine;
  route<early_shared>(a,trace,mark);
#else
  route(a,trace,mark);
#endif
#ifdef KLD_INT4_MOE
  if constexpr (!Affine) {
    kld_quantize_int4_groups(a.input,moe_quantized(a),kHidden/128);
  }
#endif
#ifdef KLD_CTA_LOCAL_TOP8
  kld_grid_stamp(trace,2*(mark+1));
  __syncthreads();
  kld_grid_stamp(trace,2*(mark+1)+1);
#else
  kld_grid_sync(grid,trace,mark+1);
#endif
#ifdef KLD_PREFIX_CAN_PROFILE
  phase_stamp(trace,base);
#endif
#ifdef KLD_MOE_ACTIVATION
  if constexpr (!Affine) {
    routed_gate_activation(a);
#ifdef KLD_PREFIX_CAN_PROFILE
    phase_stamp(trace,base+1);
#endif
  } else
#endif
  {
#ifdef KLD_MOE_EARLY_SHARED_GATE
    if constexpr (early_shared) {
      routed_mma_rows<kHidden, 2*kIntermediate, false, ExpertRange::routed>(a, a.gate_up);
    } else
#endif
    {
      project<kHidden, 2*kIntermediate, false, Affine>(a, a.gate_up);
    }
    kld_grid_sync(grid,trace,mark+2);
#ifdef KLD_PREFIX_CAN_PROFILE
    phase_stamp(trace,base+1);
#endif
    for (int i = t; i < kSlots * kIntermediate; i += stride) {
      const int slot = i / kIntermediate, col = i % kIntermediate;
      float gate = 0, up = 0;
#ifdef KLD_MOE_GATE_SPLIT_MAJOR
      if constexpr (!Affine) {
        #pragma unroll
        for (int j = 0; j < kHidden/split_k; ++j) {
          const int offset = (j*kSlots+slot)*2*kIntermediate+col;
          gate += a.partials[offset];
          up += a.partials[offset+kIntermediate];
        }
      } else
#endif
      {
        const int base = (slot * 2*kIntermediate + col) * (kHidden/split_k);
        for (int j = 0; j < kHidden/split_k; ++j) {
          gate += a.partials[base+j];
          up += a.partials[base+kIntermediate*(kHidden/split_k)+j];
        }
      }
      a.activation[i] = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
    }
  }
  kld_grid_sync(grid,trace,mark+3);
#ifdef KLD_INT4_MOE
  if constexpr (!Affine) {
    kld_quantize_int4_groups(a.activation,moe_quantized(a),kSlots*kIntermediate/128);
    grid.sync();
  }
#endif
#ifdef KLD_PREFIX_CAN_PROFILE
  phase_stamp(trace,base+2);
#endif
#ifdef KLD_MOE_DOWN_CTA_REDUCE
  if constexpr (!Affine) routed_down_cta(a);
  else
#endif
    project<kIntermediate, kHidden, true, Affine>(a, a.down);
  kld_grid_sync(grid,trace,mark+4);
#ifdef KLD_PREFIX_CAN_PROFILE
  phase_stamp(trace,base+3);
#endif
  for (int col = t; col < kHidden; col += stride) {
    float result = 0;
    for (int slot = 0; slot < kSlots; ++slot) {
      float h = 0;
#ifdef KLD_MOE_DOWN_CTA_REDUCE
      if constexpr (!Affine) h = a.partials[slot*kHidden+col];
      else
#endif
      {
        const int base = (slot * kHidden + col) * (kIntermediate / split_k);
        for (int i = 0; i < kIntermediate / split_k; ++i) h += a.partials[base+i];
      }
      result = fmaf(a.route_weights[slot], h, result);
    }
    const BF rounded = __float2bfloat16(result);
    if constexpr (Residual) {
      a.output[col] = __float2bfloat16(__bfloat162float(rounded) +
                                      __bfloat162float(residual[col]));
    } else {
      a.output[col] = rounded;
    }
  }
}

template <bool Affine>
__global__ void cooperative_moe(MoeArgs a) {
  moe<Affine>(a);
}
}  // namespace kld_moe

template <bool Affine>
int dispatch_moe(void* arguments, int device, void* stream_handle) {
  using namespace kld_moe;
  int sms = 0, active = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err != cudaSuccess) return err;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, cooperative_moe<Affine>, kBlock, 0);
  if (err != cudaSuccess) return err;
  const int blocks = sms * std::min(active, 2);
  if (blocks == 0) return cudaErrorInvalidConfiguration;
  void* params[] = {arguments};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(cooperative_moe<Affine>), blocks, kBlock,
                                     params, 0, reinterpret_cast<cudaStream_t>(stream_handle));
}

extern "C" int launch_moe(void* arguments, int device, void* stream_handle) {
  return dispatch_moe<false>(arguments, device, stream_handle);
}

extern "C" int launch_moe_affine(void* arguments, int device, void* stream_handle) {
  return dispatch_moe<true>(arguments, device, stream_handle);
}

extern "C" int kld_moe_mma_layout() {
#if defined(KLD_INT4_MOE)
  return 4;
#elif defined(KLD_MOE_WEIGHTS_AS_A) && defined(KLD_MMA_PREFETCH_QUAD)
  return 7;
#elif defined(KLD_MOE_WEIGHTS_AS_A) && defined(KLD_MMA_VECTOR_WEIGHT_ROWS)
  return 6;
#elif defined(KLD_MOE_WEIGHTS_AS_A)
  return 5;
#elif defined(KLD_MOE_MMA) && defined(KLD_TILE_MMA_PARAMETERS)
  return 3;
#elif defined(KLD_MOE_MMA) && defined(KLD_INTERLEAVE_MMA)
  return 2;
#elif defined(KLD_MOE_MMA)
  return 1;
#else
  return 0;
#endif
}

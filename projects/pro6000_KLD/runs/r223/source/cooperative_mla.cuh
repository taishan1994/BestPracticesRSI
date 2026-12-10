#include <mma.h>
#include <type_traits>

namespace kld_mla {
#if defined(KLD_MLA_GROUPED_SCRATCH) && \
    (!defined(KLD_MLA_DIRECT_TILE_OUTPUT) || !defined(KLD_MLA_PAIR_MERGE) || !defined(KLD_STRIPED_MLA_MERGE))
#error "Grouped MLA scratch requires the matching direct producer and paired consumer"
#endif
namespace wmma = nvcuda::wmma;
constexpr int kHidden = 2304, kHeads = 32, kRank = 512, kRope = 64;
constexpr int kWidth = kRank + kRope, kQuery = 192, kFirst = kHeads*kQuery+kWidth;
#ifdef KLD_MLA_TILE_TOKENS
constexpr int kTile = KLD_MLA_TILE_TOKENS;
#else
constexpr int kTile = 64;
#endif
static_assert(kTile == 32 || kTile == 64 || kTile == 128);
using Projection = kld_kda::Projection;
#ifdef KLD_MLA_BF16_TILE_OUTPUT
constexpr bool kPackedTiles = true;
#else
constexpr bool kPackedTiles = false;
#endif
#ifdef KLD_MLA_ADAPTIVE_TILES
constexpr int kPackedTileMinLength = 12288;
#endif

__device__ inline float tile_value(BF value) { return __bfloat162float(value); }
__device__ inline float tile_value(float value) { return value; }

#ifdef KLD_MLA_STREAM_TILE_SCRATCH
__device__ __forceinline__ unsigned long long tile_stream_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
#endif

struct Args {
  const BF* input;
  Projection qkv, v, output;
  const unsigned char* kb;
  const BF* kb_scale;
  const BF* kb_zero;
  const BF* old_latent;
  const BF* old_rope;
  BF* cache;
  int length;
  int old_latent_stride;
  int old_rope_stride;
  int copy_history;
  float* partials;
  BF* first;
  BF* query;
  void* weighted;
  float* maxima;
  float* sums;
  float* factors;
  BF* latent;
  BF* values;
  BF* result;
};

__device__ void prepare_cache(const Args& a) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int step = blockDim.x * gridDim.x;
  if (a.copy_history) {
    for (int j = thread; j < a.length*kWidth; j += step) {
      const int pos = j / kWidth, d = j % kWidth;
      a.cache[j] = d < kRank ? a.old_latent[pos*a.old_latent_stride+d]
                             : a.old_rope[pos*a.old_rope_stride+d-kRank];
    }
  }
  const int last = (a.length / kTile + 1) * kTile;
  for (int j = thread; j < (last-a.length)*kWidth; j += step) {
    BF v = __float2bfloat16(0.0f);
    if (j < kRank) v = a.first[kHeads*kQuery+j];
    if (j >= kRank && j < kWidth) {
      const int d = j - kRank, even = d & ~1;
      const BF* rope = a.first + kHeads*kQuery + kRank;
      float sin, cos;
      sincosf(a.length * powf(10000.0f, -(float)even/kRope), &sin, &cos);
      const float x = __bfloat162float(rope[even]), y = __bfloat162float(rope[even+1]);
      v = __float2bfloat16(d%2 ? x*sin+y*cos : x*cos-y*sin);
    }
    a.cache[a.length*kWidth+j] = v;
  }
}

__device__ void absorb_query(const Args& a) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int step = blockDim.x * gridDim.x;
  const int lane = threadIdx.x % 32;
#ifdef KLD_MLA_QUERY_LATENT_PAIRS
  constexpr int pairs = kRank/2;
  for (int j = thread/32; j < kHeads*pairs; j += step/32) {
    const int head = j/pairs, pair = j%pairs;
    const int meta_row = pair/64;
    const BF* query = a.first + head*kQuery;
    float low = 0, high = 0;
    #pragma unroll
    for (int d = lane; d < 128; d += 32) {
      const int column = head*256+d;
      const unsigned packed = a.kb[pair*8192+column];
      const int meta = meta_row*8192+column;
      const float zero = __bfloat162float(a.kb_zero[meta]);
      const float scale = __bfloat162float(a.kb_scale[meta]);
      const float q = __bfloat162float(query[d]);
      const BF even = __float2bfloat16((float(packed&15u)-zero)*scale);
      const BF odd = __float2bfloat16((float(packed>>4)-zero)*scale);
      low = fmaf(__bfloat162float(even),q,low);
      high = fmaf(__bfloat162float(odd),q,high);
    }
    for (int d = 16; d > 0; d /= 2) {
      low += __shfl_down_sync(0xffffffff,low,d);
      high += __shfl_down_sync(0xffffffff,high,d);
    }
    if (lane == 0) {
      auto* output = reinterpret_cast<__nv_bfloat162*>(a.query + head*kWidth);
      output[pair] = __floats2bfloat162_rn(low,high);
    }
  }
#else
  for (int j = thread/32; j < kHeads*kRank; j += step/32) {
    const int head = j / kRank, latent = j % kRank;
    const int meta_row = latent/128, packed_row = latent/2;
    const BF* query = a.first + head*kQuery;
    float sum = 0;
    #pragma unroll
    for (int d = lane; d < 128; d += 32) {
      const int column = head*256+d;
      const int raw = (a.kb[packed_row*8192+column] >> ((latent%2)*4)) & 15;
      const int meta = meta_row*8192+column;
      const BF weight = __float2bfloat16((raw-__bfloat162float(a.kb_zero[meta])) *
                                           __bfloat162float(a.kb_scale[meta]));
      sum = fmaf(__bfloat162float(weight), __bfloat162float(query[d]), sum);
    }
    for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) a.query[head*kWidth+latent] = __float2bfloat16(sum);
  }
#endif
  for (int i = thread; i < kHeads*kRope; i += step) {
    const int head = i/kRope, d = i%kRope, even = d & ~1;
    const BF* q = a.first + head*kQuery+128;
    float sin, cos;
    sincosf(a.length * powf(10000.0f, -(float)even/kRope), &sin, &cos);
    const float x = __bfloat162float(q[even]), y = __bfloat162float(q[even+1]);
    a.query[head*kWidth+kRank+d] = __float2bfloat16(d%2 ? x*sin+y*cos : x*cos-y*sin);
  }
}

#ifdef KLD_MLA_DIRECT_TILE_OUTPUT
__device__ __forceinline__ unsigned value_pair(const BF* keys) {
  const __nv_bfloat16_raw first = keys[0], second = keys[kWidth];
  return unsigned(first.x) | (unsigned(second.x) << 16);
}

// m16n8k16 assigns two adjacent output columns in each of two rows to a lane.
__device__ void weighted_fragment(const BF* probabilities, const BF* values, BF* output,
                                  int output_stride = kRank) {
  const int lane = threadIdx.x%32, row = lane/4, pair = 2*(lane%4);
  const unsigned* first_prob = reinterpret_cast<const unsigned*>(probabilities+row*kTile+pair);
  const unsigned* second_prob = first_prob+4*kTile;
  const BF* value = values+pair*kWidth+row;
  #pragma unroll
  for (int column = 0; column < 16; column += 8) {
    float a = 0, b = 0, c = 0, d = 0;
    for (int token = 0; token < kTile; token += 16) {
      const int q = token/2;
      const BF* v = value+token*kWidth+column;
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                   : "r"(first_prob[q]), "r"(second_prob[q]),
                     "r"(first_prob[q+4]), "r"(second_prob[q+4]),
                     "r"(value_pair(v)), "r"(value_pair(v+8*kWidth)));
    }
    auto* first = reinterpret_cast<__nv_bfloat162*>(output+row*output_stride+column+pair);
    // The second MMA row is eight rows away; the store pointer counts BF16 pairs.
    auto* second = first+4*output_stride;
#ifdef KLD_MLA_STREAM_TILE_SCRATCH
    const __nv_bfloat162_raw raw_first = __floats2bfloat162_rn(a,b);
    const __nv_bfloat162_raw raw_second = __floats2bfloat162_rn(c,d);
    const auto low = unsigned(raw_first.x) | (unsigned(raw_first.y) << 16);
    const auto high = unsigned(raw_second.x) | (unsigned(raw_second.y) << 16);
    const auto policy = tile_stream_policy();
    asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(first), "r"(low), "l"(policy) : "memory");
    asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(second), "r"(high), "l"(policy) : "memory");
#else
    first[0] = __floats2bfloat162_rn(a,b);
    second[0] = __floats2bfloat162_rn(c,d);
#endif
  }
}
#endif

template <bool PackedTiles>
__device__ void attention_tiles(const Args& a, int tiles) {
  using TileValue = std::conditional_t<PackedTiles,BF,float>;
  const int t = threadIdx.x, warp = t / 32;
  __shared__ __align__(32) float logits[16*kTile];
  __shared__ __align__(32) BF probabilities[16*kTile];
  __shared__ __align__(32) float converted[8][16*16];
#ifdef KLD_MLA_COLOCATE_HEAD_GROUPS
  constexpr bool colocate = PackedTiles;
#else
  constexpr bool colocate = false;
#endif
  for (int task = colocate ? 2*blockIdx.x : blockIdx.x; task < 2*tiles;
       task += colocate ? (task%2 == 0 ? 1 : 2*gridDim.x-1) : gridDim.x) {
    const int tile = task / 2, start_head = (task%2)*16;
    const BF* keys = a.cache + tile*kTile*kWidth;
    const BF* q = a.query + start_head*kWidth;
    if (warp < kTile/16) {
      wmma::fragment<wmma::accumulator,16,16,16,float> accum;
      wmma::fill_fragment(accum, 0.0f);
      for (int k = 0; k < kWidth; k += 16) {
        wmma::fragment<wmma::matrix_a,16,16,16,BF,wmma::row_major> query;
        wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::col_major> key;
        wmma::load_matrix_sync(query,q+k,kWidth);
        wmma::load_matrix_sync(key,keys+warp*16*kWidth+k,kWidth);
        wmma::mma_sync(accum,query,key,accum);
      }
      wmma::store_matrix_sync(logits+warp*16,accum,kTile,wmma::mem_row_major);
    }
    __syncthreads();
#ifdef KLD_MLA_WARP_SOFTMAX
    const int valid = min(kTile,a.length+1-tile*kTile);
    const int lane = t % 32;
    for (int h = warp; h < 16; h += 8) {
      float scores[kTile/32];
      float maximum = -CUDART_INF_F;
      #pragma unroll
      for (int chunk = 0; chunk < kTile/32; ++chunk) {
        const int token = chunk*32+lane;
        scores[chunk] = token < valid ? logits[h*kTile+token] : -CUDART_INF_F;
        maximum = fmaxf(maximum,scores[chunk]);
      }
      for (int d = 16; d > 0; d /= 2)
        maximum = fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,d));
      maximum = __shfl_sync(0xffffffff,maximum,0);
      const float scale = rsqrtf(192.0f);
      float sum = 0;
      #pragma unroll
      for (int chunk = 0; chunk < kTile/32; ++chunk) {
        const float p = expf((scores[chunk]-maximum)*scale);
        probabilities[h*kTile+chunk*32+lane] = __float2bfloat16(p);
        sum += p;
      }
      for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff,sum,d);
      if (lane == 0) {
        const int off = tile*kHeads+start_head+h;
        a.maxima[off] = maximum*scale;
        a.sums[off] = sum;
      }
    }
#else
    if (t < 16) {
      const int valid = min(kTile, a.length+1-tile*kTile);
      float maximum = -CUDART_INF_F, sum = 0;
      for (int j = 0; j < valid; ++j) maximum = fmaxf(maximum,logits[t*kTile+j]);
      for (int j = 0; j < kTile; ++j) {
        const float prob = j < valid ? expf((logits[t*kTile+j]-maximum)*rsqrtf(192.0f)) : 0;
        probabilities[t*kTile+j] = __float2bfloat16(prob);
        sum += prob;
      }
      const int off = tile*kHeads+start_head+t;
      a.maxima[off] = maximum*rsqrtf(192.0f);
      a.sums[off] = sum;
    }
#endif
    __syncthreads();
    for (int chunk = warp; chunk < kRank/16; chunk += blockDim.x/32) {
      auto* dst = static_cast<TileValue*>(a.weighted)+(tile*kHeads+start_head)*kRank+chunk*16;
#ifdef KLD_MLA_DIRECT_TILE_OUTPUT
      if constexpr (PackedTiles) {
#ifdef KLD_MLA_GROUPED_SCRATCH
        constexpr int group = KLD_MLA_GROUPED_SCRATCH;
        static_assert(group % 64 == 0 && kRank % group == 0);
        const int column = chunk*16;
        auto* grouped = static_cast<BF*>(a.weighted)
                        +(start_head*(kRank/group)+column/group)*tiles*group
                        +tile*group+column%group;
        weighted_fragment(probabilities,keys+column,grouped,tiles*kRank);
#else
        weighted_fragment(probabilities,keys+chunk*16,dst);
#endif
        continue;
      }
#endif
      wmma::fragment<wmma::accumulator,16,16,16,float> accum;
      wmma::fill_fragment(accum,0.0f);
      for (int j = 0; j < kTile; j += 16) {
        wmma::fragment<wmma::matrix_a,16,16,16,BF,wmma::row_major> prob;
        wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::row_major> value;
        wmma::load_matrix_sync(prob,probabilities+j,kTile);
        wmma::load_matrix_sync(value,keys+j*kWidth+chunk*16,kWidth);
        wmma::mma_sync(accum,prob,value,accum);
      }
      if constexpr (PackedTiles) {
        wmma::store_matrix_sync(converted[warp],accum,16,wmma::mem_row_major);
        __syncwarp();
        for (int value = (t%32)*2; value < 256; value += 64) {
          const int offset = value/16*kRank+value%16;
          reinterpret_cast<__nv_bfloat162*>(dst+offset)[0] =
              __floats2bfloat162_rn(converted[warp][value],converted[warp][value+1]);
        }
        __syncwarp();
      } else {
        wmma::store_matrix_sync(dst,accum,kRank,wmma::mem_row_major);
      }
    }
    __syncthreads();
  }
}

#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
#ifndef KLD_MLA_PAIR_MERGE
#error "Local tile factors require the paired merge"
#endif
__device__ void normalize_tile_factors(const Args& a, int tiles, int h, float* factors, int factor_stride) {
  const int t = threadIdx.x;
#else
__device__ void normalize_tiles(const Args& a, int tiles) {
  const int h = blockIdx.x, t = threadIdx.x;
  if (h >= kHeads) return;
#endif
  __shared__ float lanes[8], peak, inv_z;
  float local = -CUDART_INF_F;
  for (int i = t; i < tiles; i += blockDim.x)
    local = fmaxf(local,a.maxima[i*kHeads+h]);
  for (int d = 16; d > 0; d /= 2)
    local = fmaxf(local,__shfl_down_sync(0xffffffff,local,d));
  if (t % 32 == 0) lanes[t/32] = local;
  __syncthreads();
  if (t == 0) {
    peak = lanes[0];
    for (int i = 1; i < 8; ++i) peak = fmaxf(peak,lanes[i]);
  }
  __syncthreads();
  local = 0;
  for (int i = t; i < tiles; i += blockDim.x) {
    const int offset = i*kHeads+h;
    const float w = expf(a.maxima[offset]-peak);
#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
    factors[i*factor_stride] = w;
#else
    a.factors[offset] = w;
#endif
    local = fmaf(w,a.sums[offset],local);
  }
  for (int d = 16; d > 0; d /= 2) local += __shfl_down_sync(0xffffffff,local,d);
  if (t % 32 == 0) lanes[t/32] = local;
  __syncthreads();
  if (t == 0) {
    float total = 0;
    for (float part : lanes) total += part;
    inv_z = 1.0f / total;
  }
  __syncthreads();
#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
  for (int i = t; i < tiles; i += blockDim.x) factors[i*factor_stride] *= inv_z;
#else
  for (int i = t; i < tiles; i += blockDim.x) a.factors[i*kHeads+h] *= inv_z;
#endif
}

#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
__device__ void normalize_tiles(const Args& a, int tiles) {
  const int h = blockIdx.x;
  if (h < kHeads) normalize_tile_factors(a,tiles,h,a.factors+h,kHeads);
}
#endif

template <bool PackedTiles>
__device__ void combine(const Args& a, int tiles) {
  using TileValue = std::conditional_t<PackedTiles,BF,float>;
  const auto* weighted = static_cast<const TileValue*>(a.weighted);
#ifndef KLD_STRIPED_MLA_MERGE
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int step = gridDim.x*blockDim.x;
#endif
#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
  constexpr int factor_capacity = 512;
  const bool local_factors = PackedTiles && tiles <= factor_capacity;
  if (!local_factors)
#endif
  {
    normalize_tiles(a,tiles);
    cg::this_grid().sync();
  }
#ifdef KLD_STRIPED_MLA_MERGE
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#ifdef KLD_MLA_PAIR_MERGE
  if constexpr (PackedTiles) {
    __shared__ float2 pairs[8][32];
    const auto* packed = reinterpret_cast<const __nv_bfloat162*>(weighted);
    auto* latent = reinterpret_cast<__nv_bfloat162*>(a.latent);
    for (int task = blockIdx.x; task < kHeads*kRank/64; task += gridDim.x) {
      const int pair = 32*task+lane, h = 2*pair/kRank;
      const float* factors = a.factors+h;
      int factor_stride = kHeads;
#ifdef KLD_MLA_LOCAL_PAIR_FACTORS
      __shared__ float cached_factors[factor_capacity];
      if (local_factors) {
        normalize_tile_factors(a,tiles,h,cached_factors,1);
        __syncthreads();
        factors = cached_factors;
        factor_stride = 1;
      }
#endif
      float2 v = {};
      for (int i = warp; i < tiles; i += 8) {
        const float factor = factors[i*factor_stride];
#ifdef KLD_MLA_GROUPED_SCRATCH
        constexpr int pairs_per_group = KLD_MLA_GROUPED_SCRATCH/2;
        const int index = (pair/pairs_per_group*tiles+i)*pairs_per_group+pair%pairs_per_group;
        const float2 x = __bfloat1622float2(packed[index]);
#else
        const float2 x = __bfloat1622float2(packed[i*kHeads*kRank/2+pair]);
#endif
        v.x = fmaf(factor,x.x,v.x);
        v.y = fmaf(factor,x.y,v.y);
      }
      pairs[warp][lane] = v;
      __syncthreads();
      if (warp == 0) {
        float2 total = {};
        for (int i = 0; i < 8; ++i) {
          total.x += pairs[i][lane].x;
          total.y += pairs[i][lane].y;
        }
        latent[pair] = __floats2bfloat162_rn(total.x,total.y);
      }
      __syncthreads();
    }
  } else
#endif
  {
    __shared__ float pieces[8][32];
    for (int task = blockIdx.x; task < kHeads*kRank/32; task += gridDim.x) {
      const int column = 32*task+lane;
      const int h = column/kRank;
      float v = 0;
      for (int i = warp; i < tiles; i += 8)
        v = fmaf(a.factors[i*kHeads+h],tile_value(weighted[i*kHeads*kRank+column]),v);
      pieces[warp][lane] = v;
      __syncthreads();
      if (warp == 0) {
        float total = 0;
        for (int i = 0; i < 8; ++i) total += pieces[i][lane];
        a.latent[column] = __float2bfloat16(total);
      }
      __syncthreads();
    }
  }
#else
  for (int j = thread; j < kHeads*kRank; j += step) {
    float v = 0;
    for (int i = 0; i < tiles; ++i)
      v = fmaf(a.factors[i*kHeads+j/kRank],tile_value(weighted[i*kHeads*kRank+j]),v);
    a.latent[j] = __float2bfloat16(v);
  }
#endif
}

template <bool PackedTiles>
__device__ void weighted_attention(const Args& a, int tiles, unsigned long long* trace) {
  const auto grid = cg::this_grid();
  attention_tiles<PackedTiles>(a,tiles);
  kld_grid_sync(grid,trace,35);
  phase_stamp(trace,5);
  combine<PackedTiles>(a,tiles);
}

template <bool Finish = true, bool PackedTiles = kPackedTiles>
__device__ void attention(const Args& a, unsigned long long* trace) {
  auto grid = cg::this_grid();
  projection_partials<4>(a.input,a.qkv.weights,a.qkv.scales,a.qkv.zeros,
                         a.partials,kHidden,kFirst,kHidden/kKldSplitK);
  kld_grid_sync(grid,trace,32);
  projection_finish(a.partials,a.first,kFirst,kHidden/kKldSplitK);
  kld_grid_sync(grid,trace,33);
  prepare_cache(a);
  absorb_query(a);
  kld_grid_sync(grid,trace,34);
  phase_stamp(trace,4);
  const int tiles = a.length/kTile+1;
#if defined(KLD_MLA_ADAPTIVE_TILES) && !defined(KLD_MLA_SPECIALIZED_TILE_KERNELS)
  if (a.length >= kPackedTileMinLength) weighted_attention<true>(a,tiles,trace);
  else weighted_attention<false>(a,tiles,trace);
#else
  weighted_attention<PackedTiles>(a,tiles,trace);
#endif
  kld_grid_sync(grid,trace,36);
  phase_stamp(trace,6);
  projection_partials<4,128>(a.latent,a.v.weights,a.v.scales,a.v.zeros,
                             a.partials,kRank,kHeads*128,kRank/kKldSplitK);
  kld_grid_sync(grid,trace,37);
  projection_finish(a.partials,a.values,kHeads*128,kRank/kKldSplitK);
  kld_grid_sync(grid,trace,38);
  phase_stamp(trace,7);
  projection_partials<4>(a.values,a.output.weights,a.output.scales,a.output.zeros,
                         a.partials,kHeads*128,kHidden,kHeads*128/kKldSplitK);
  kld_grid_sync(grid,trace,39);
  if constexpr (Finish) projection_finish(a.partials,a.result,kHidden,kHeads*128/kKldSplitK);
}
}  // namespace kld_mla

#define KLD_PROJECTION_DEVICE_ONLY
#include "cooperative_projection.cu"
#include "grid_span.cuh"

namespace kld_kda {
constexpr int kHidden = 2304;
constexpr int kHeads = 32;
constexpr int kChannels = kHeads * 128;
constexpr int kBlock = 256;

struct Projection {
  const unsigned char* weights;
  const BF* scales;
  const BF* zeros;
};

struct KDAArgs {
  const BF* input;
  Projection qkvg;
  Projection output;
  const BF* beta_weights;
  const BF* conv_weights;
  float* state;
  BF* windows[3];
  float* partials;
  BF* projections;
  BF* recurrent_output;
  BF* result;
};

__device__ inline float sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ inline float convolve(BF v, BF* window, const BF* w, int col) {
  const BF a = window[col];
  const BF b = window[kChannels + col];
  const BF c = window[2 * kChannels + col];
  const float sum = __bfloat162float(a) * __bfloat162float(w[0])
                  + __bfloat162float(b) * __bfloat162float(w[1])
                  + __bfloat162float(c) * __bfloat162float(w[2])
                  + __bfloat162float(v) * __bfloat162float(w[3]);
  window[col] = b;
  window[kChannels + col] = c;
  window[2 * kChannels + col] = v;
  return __bfloat162float(__float2bfloat16(sum * sigmoid(sum)));
}

__device__ __forceinline__ BF recurrent_projection(const KDAArgs& a, int col) {
#ifdef KLD_KDA_FUSED_PROJECTION_FINISH
  constexpr int splits = kHidden/kKldSplitK;
  float sum = 0;
  #pragma unroll
  for (int split = 0; split < splits; ++split) sum += a.partials[col*splits+split];
  return __float2bfloat16(sum);
#else
  return a.projections[col];
#endif
}

#ifdef KLD_KDA_STATE_L1
__device__ __forceinline__ float read_retained_state(const float* element) {
  float value;
  asm("ld.global.L1::evict_last.f32 %0, [%1];" : "=f"(value) : "l"(element));
  return value;
}
#endif

#ifdef KLD_KDA_SPECIALIZED_COMPONENTS
template <int Component>
__device__ __forceinline__ void prepare_component(const KDAArgs& a, int head, int lane,
                                                   float* destination) {
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int channel = lane + half*64;
    const int col = head*128 + channel;
    const int projected = Component*kChannels + col;
    const BF value = recurrent_projection(a,projected);
    if constexpr (Component == 3) {
      destination[channel] = sigmoid(-__bfloat162float(value));
    } else {
      const float result = convolve(value,a.windows[Component],a.conv_weights+4*projected,col);
      destination[channel] = Component == 0 ? result*rsqrtf(128.0f) : result;
    }
  }
}
#endif

#ifdef KLD_KDA_PRECOMPUTE_BETA
__device__ __forceinline__ void precompute_beta(const KDAArgs& a, int head) {
  __shared__ float lanes[8];
  const int t = threadIdx.x;
  float local = 0;
  for (int i = t; i < kHidden; i += blockDim.x) {
    local = fmaf(__bfloat162float(a.input[i]),
                 __bfloat162float(a.beta_weights[head*kHidden+i]),local);
  }
  for (int d = 16; d > 0; d /= 2) local += __shfl_down_sync(0xffffffff,local,d);
  if ((t&31) == 0) lanes[t/32] = local;
  __syncthreads();
  if (t == 0) {
    float sum = 0;
    for (float part : lanes) sum += part;
    // Only the recurrent CTA for this head consumes or replaces this slot.
    a.recurrent_output[head*128] = __float2bfloat16(sum);
  }
}
#endif

template <bool CacheState>
__device__ void recurrent(const KDAArgs& a) {
  // Each active CTA owns one head and each of its first 128 threads a value column.
  const int head = blockIdx.x;
  if (head >= kHeads) return;
  __shared__ float query[128], key[128], value[128], decay[128];
  __shared__ float beta;
  const int t = threadIdx.x;
#ifdef KLD_KDA_PRECOMPUTE_BETA
  if (t == 0) beta = sigmoid(__bfloat162float(a.recurrent_output[head*128]));
#else
  __shared__ float beta_sum[8];
  float local_beta = 0.0f;
  for (int i = t; i < kHidden; i += blockDim.x) {
    local_beta = fmaf(__bfloat162float(a.input[i]),
                     __bfloat162float(a.beta_weights[head*kHidden + i]), local_beta);
  }
  for (int d = 16; d > 0; d /= 2) local_beta += __shfl_down_sync(0xffffffff, local_beta, d);
  if ((t & 31) == 0) beta_sum[t / 32] = local_beta;
#endif
#if defined(KLD_KDA_SPECIALIZED_COMPONENTS)
  const int lane = t % 64;
  switch (t / 64) {
    case 0: prepare_component<0>(a,head,lane,query); break;
    case 1: prepare_component<1>(a,head,lane,key); break;
    case 2: prepare_component<2>(a,head,lane,value); break;
    case 3: prepare_component<3>(a,head,lane,decay); break;
  }
#elif defined(KLD_KDA_COMPONENT_WARPS)
  const int component = t / 64;
  float* prepared[4] = {query,key,value,decay};
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int channel = t % 64 + half*64;
    const int col = 128*head + channel;
    const int projected = component*kChannels + col;
    const BF v = recurrent_projection(a,projected);
    if (component == 3) {
      prepared[component][channel] = sigmoid(-__bfloat162float(v));
    } else {
      const float result = convolve(v,a.windows[component],a.conv_weights+4*projected,col);
      prepared[component][channel] = component == 0 ? result*rsqrtf(128.0f) : result;
    }
  }
#else
  if (t < 128) {
    const int col = 128 * head + t;
    query[t] = convolve(recurrent_projection(a,col), a.windows[0],
                        a.conv_weights + col * 4, col) * rsqrtf(128.0f);
    key[t] = convolve(recurrent_projection(a,kChannels+col), a.windows[1],
                      a.conv_weights + (kChannels + col) * 4, col);
    value[t] = convolve(recurrent_projection(a,2*kChannels+col), a.windows[2],
                        a.conv_weights + (2*kChannels + col) * 4, col);
    decay[t] = sigmoid(-__bfloat162float(recurrent_projection(a,3*kChannels+col)));
  }
#endif
  __syncthreads();
#ifndef KLD_KDA_PRECOMPUTE_BETA
  if (t == 0) {
    float sum = 0;
    for (int i = 0; i < 8; ++i) sum += beta_sum[i];
    beta = sigmoid(__bfloat162float(__float2bfloat16(sum)));
  }
  __syncthreads();
#endif
#ifdef KLD_KDA_TWO_STRIPES
  // Both halves of the CTA update distinct rows of the same recurrent head.
  __shared__ float stripe_sums[2][128], stripe_outputs[2][128];
  const int column = t % 128, stripe = t / 128;
  const int first_key = stripe*64;
  float* state = a.state + head*128*128 + column;
  float prediction = 0;
#if defined(KLD_KDA_STATE_REGISTER_ROWS)
  static_assert(KLD_KDA_STATE_REGISTER_ROWS > 0 && KLD_KDA_STATE_REGISTER_ROWS <= 64);
  constexpr int cached_rows = CacheState ? KLD_KDA_STATE_REGISTER_ROWS : 0;
  float leading[CacheState ? cached_rows : 1];
  #pragma unroll
  for (int i = 0; i < cached_rows; ++i) {
    const int k = first_key+i;
    leading[i] = state[k*128]*decay[k];
    prediction = fmaf(leading[i],key[k],prediction);
  }
  for (int k = first_key+cached_rows; k < first_key+64; ++k)
    prediction = fmaf(state[k*128]*decay[k],key[k],prediction);
#elif defined(KLD_KDA_STATE_L1)
  for (int k = first_key; k < first_key+64; ++k)
    prediction = fmaf(read_retained_state(state+k*128)*decay[k],key[k],prediction);
#elif defined(KLD_KDA_RECURRENCE_ILP)
  float prediction_odd = 0;
  #pragma unroll 4
  for (int k = first_key; k < first_key+64; k += 2) {
    prediction = fmaf(state[k*128]*decay[k],key[k],prediction);
    prediction_odd = fmaf(state[(k+1)*128]*decay[k+1],key[k+1],prediction_odd);
  }
  prediction += prediction_odd;
#else
  for (int k = first_key; k < first_key+64; ++k)
    prediction = fmaf(state[k*128]*decay[k],key[k],prediction);
#endif
  stripe_sums[stripe][column] = prediction;
  __syncthreads();
  const float residual = (value[column] -
                          (stripe_sums[0][column]+stripe_sums[1][column]))*beta;
  float output = 0;
#if defined(KLD_KDA_STATE_REGISTER_ROWS)
  #pragma unroll
  for (int i = 0; i < cached_rows; ++i) {
    const int k = first_key+i;
    const float updated = fmaf(key[k],residual,leading[i]);
    state[k*128] = updated;
    output = fmaf(updated,query[k],output);
  }
  for (int k = first_key+cached_rows; k < first_key+64; ++k) {
    const float updated = fmaf(key[k],residual,state[k*128]*decay[k]);
    state[k*128] = updated;
    output = fmaf(updated,query[k],output);
  }
#elif defined(KLD_KDA_RECURRENCE_ILP)
  float output_odd = 0;
  #pragma unroll 4
  for (int k = first_key; k < first_key+64; k += 2) {
    const float updated = fmaf(key[k],residual,state[k*128]*decay[k]);
    const float updated_odd = fmaf(key[k+1],residual,state[(k+1)*128]*decay[k+1]);
    state[k*128] = updated;
    state[(k+1)*128] = updated_odd;
    output = fmaf(updated,query[k],output);
    output_odd = fmaf(updated_odd,query[k+1],output_odd);
  }
  output += output_odd;
#else
  for (int k = first_key; k < first_key+64; ++k) {
    const float updated = fmaf(key[k],residual,state[k*128]*decay[k]);
    state[k*128] = updated;
    output = fmaf(updated,query[k],output);
  }
#endif
  stripe_outputs[stripe][column] = output;
  __syncthreads();
  if (stripe == 0) {
    a.recurrent_output[head*128+column] =
        __float2bfloat16(stripe_outputs[0][column]+stripe_outputs[1][column]);
  }
#else
  if (t >= 128) return;
  float* state = a.state + head * 128 * 128 + t;
  float prediction = 0.0f;
  // First pass predicts an output value from the decayed previous state.
  for (int k = 0; k < 128; ++k) {
    prediction = fmaf(state[k*128] * decay[k], key[k], prediction);
  }
  const float residual = (value[t] - prediction) * beta;
  float output = 0.0f;
  for (int k = 0; k < 128; ++k) {
    const float updated = fmaf(key[k], residual, state[k*128] * decay[k]);
    state[k*128] = updated;
    output = fmaf(updated, query[k], output);
  }
  a.recurrent_output[head * 128 + t] = __float2bfloat16(output);
#endif
}

#ifdef KLD_WIDE_RECURRENT
__device__ inline float* recurrent_metadata(const KDAArgs& a) {
#ifdef KLD_KDA_FUSED_PREPARE
  return a.partials + 4*kChannels*(kHidden/kKldSplitK);
#else
  return a.partials;
#endif
}

__device__ void prepare_beta(const KDAArgs& a, int head, float* metadata) {
  __shared__ float beta_sum[8];
  const int t = threadIdx.x;
  float local = 0;
  for (int i = t; i < kHidden; i += blockDim.x)
    local = fmaf(__bfloat162float(a.input[i]),
                 __bfloat162float(a.beta_weights[head*kHidden+i]),local);
  for (int d = 16; d > 0; d /= 2) local += __shfl_down_sync(0xffffffff,local,d);
  if (t % 32 == 0) beta_sum[t/32] = local;
  __syncthreads();
  if (t == 0) {
    float total = 0;
    for (float part : beta_sum) total += part;
    metadata[head] = sigmoid(__bfloat162float(__float2bfloat16(total)));
  }
}

#ifdef KLD_KDA_TILE_QKVG
__device__ void project_qkvg_and_prepare(const KDAArgs& a) {
  constexpr int rows = 16, splits = kHidden/kKldSplitK;
  __shared__ float partials[splits][rows];
  float* metadata = recurrent_metadata(a);
  const int t = threadIdx.x, lane = t%32, warp = t/32;
  const auto* inputs = reinterpret_cast<const unsigned*>(a.input);
  for (int tile = blockIdx.x; tile < 4*kChannels/rows; tile += gridDim.x) {
    for (int split = warp; split < splits; split += kBlock/32) {
      const auto result = kld_project_weight_rows<true>(a.qkvg.weights,a.qkvg.scales,
                                                       a.qkvg.zeros,inputs,kHidden,tile,split);
      if (lane%4 == 0) {
        partials[split][lane/4] = result.x;
        partials[split][lane/4+8] = result.y;
      }
    }
    __syncthreads();
    if (t < rows) {
      const int element = tile*rows+t, component = element/kChannels;
      const int column = element%kChannels;
      float sum = 0;
      #pragma unroll
      for (int split = 0; split < splits; ++split) sum += partials[split][t];
      const BF projected = __float2bfloat16(sum);
      if (component == 3) {
        metadata[kHeads+column] = sigmoid(-__bfloat162float(projected));
      } else {
        a.projections[element] = __float2bfloat16(
            convolve(projected,a.windows[component],a.conv_weights+element*4,column));
      }
    }
    __syncthreads();
  }
  const int head = int(blockIdx.x) - (int(gridDim.x)-kHeads);
  if (head >= 0) prepare_beta(a,head,metadata);
}
#endif

#ifdef KLD_KDA_FUSED_PREPARE
__device__ void finish_and_prepare_recurrent(const KDAArgs& a) {
  float* metadata = recurrent_metadata(a);
  if (blockIdx.x < kHeads) {
    prepare_beta(a,blockIdx.x,metadata);
    return;
  }
  constexpr int splits = kHidden/kKldSplitK;
  const int first = (blockIdx.x-kHeads)*blockDim.x+threadIdx.x;
  const int stride = (gridDim.x-kHeads)*blockDim.x;
  for (int j = first; j < 4*kChannels; j += stride) {
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < splits; ++i) sum += a.partials[j*splits+i];
    const BF projected = __float2bfloat16(sum);
    const int component = j/kChannels, column = j%kChannels;
    if (component == 3) {
      metadata[kHeads+column] = sigmoid(-__bfloat162float(projected));
    } else {
      a.projections[j] = __float2bfloat16(
          convolve(projected,a.windows[component],a.conv_weights+j*4,column));
    }
  }
}
#else
__device__ void prepare_recurrent(const KDAArgs& a) {
  const int head = blockIdx.x;
  if (head >= kHeads) return;
  __shared__ float beta_sum[8];
  const int t = threadIdx.x;
  float local = 0;
  for (int i = t; i < kHidden; i += blockDim.x)
    local = fmaf(__bfloat162float(a.input[i]),
                 __bfloat162float(a.beta_weights[head*kHidden+i]),local);
  for (int d = 16; d > 0; d /= 2) local += __shfl_down_sync(0xffffffff,local,d);
  if (t % 32 == 0) beta_sum[t/32] = local;
  if (t < 128) {
    const int col = head*128+t;
    #pragma unroll
    for (int gate = 0; gate < 3; ++gate) {
      const int j = gate*kChannels+col;
      a.projections[j] = __float2bfloat16(convolve(a.projections[j],a.windows[gate],
                                                   a.conv_weights+j*4,col));
    }
    a.partials[kHeads+col] = sigmoid(-__bfloat162float(a.projections[3*kChannels+col]));
  }
  __syncthreads();
  if (t == 0) {
    float total = 0;
    for (float part : beta_sum) total += part;
    a.partials[head] = sigmoid(__bfloat162float(__float2bfloat16(total)));
  }
}
#endif

__device__ void recurrent_wide(const KDAArgs& a) {
  if (blockIdx.x >= 4*kHeads) return;
  const int head = blockIdx.x/4, lane = threadIdx.x%32, stripe = threadIdx.x/32;
  const int col = (blockIdx.x%4)*32+lane, absolute_col = head*128+col;
  __shared__ float partial[8][32], residual[32];
  float current[16];
  float prediction = 0;
  float* state = a.state + head*128*128+col;
  const float* metadata = recurrent_metadata(a);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = 8*i+stripe;
    current[i] = state[k*128]*metadata[kHeads+head*128+k];
    const float key = __bfloat162float(a.projections[kChannels+head*128+k]);
    prediction = fmaf(current[i],key,prediction);
  }
  partial[stripe][lane] = prediction;
  __syncthreads();
  if (stripe == 0) {
    float total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i][lane];
    const float v = __bfloat162float(a.projections[2*kChannels+absolute_col]);
    residual[lane] = (v-total)*metadata[head];
  }
  __syncthreads();
  float output = 0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = 8*i+stripe;
    const float key = __bfloat162float(a.projections[kChannels+head*128+k]);
    const float update = fmaf(key,residual[lane],current[i]);
    state[k*128] = update;
    const float q = __bfloat162float(a.projections[head*128+k])*rsqrtf(128.0f);
    output = fmaf(update,q,output);
  }
  partial[stripe][lane] = output;
  __syncthreads();
  if (stripe == 0) {
    float total=0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i][lane];
    a.recurrent_output[absolute_col] = __float2bfloat16(total);
  }
}
#endif

template <bool Finish = true, bool CacheState = true>
__device__ void attention(KDAArgs a, unsigned long long* trace = nullptr, int mark = 0) {
  const auto grid = cg::this_grid();
#ifdef KLD_KDA_STATE_PREFETCH
  constexpr int floats_per_line = 128/sizeof(float);
  constexpr int prefetch_threads = 64;
  if (threadIdx.x < prefetch_threads) {
    for (int i = blockIdx.x*prefetch_threads+threadIdx.x;
         i < kHeads*128*128/floats_per_line; i += gridDim.x*prefetch_threads) {
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.state+i*floats_per_line));
    }
  }
#endif
#ifdef KLD_KDA_TILE_QKVG
  project_qkvg_and_prepare(a);
  kld_grid_sync(grid,trace,mark);
#else
  projection_partials<4>(a.input, a.qkvg.weights, a.qkvg.scales, a.qkvg.zeros,
                         a.partials, kHidden, 4*kChannels, kHidden/kKldSplitK);
#ifdef KLD_KDA_PRECOMPUTE_BETA
  const int beta_head = int(blockIdx.x) - (int(gridDim.x)-kHeads);
  if (beta_head >= 0) precompute_beta(a,beta_head);
#endif
  kld_grid_sync(grid,trace,mark);
#ifdef KLD_KDA_FUSED_PREPARE
  finish_and_prepare_recurrent(a);
  kld_grid_sync(grid,trace,mark+1);
#elif !defined(KLD_KDA_FUSED_PROJECTION_FINISH) || defined(KLD_WIDE_RECURRENT)
  projection_finish(a.partials, a.projections, 4*kChannels, kHidden/kKldSplitK);
  kld_grid_sync(grid,trace,mark+1);
#endif
#endif
#ifdef KLD_WIDE_RECURRENT
#ifndef KLD_KDA_FUSED_PREPARE
  prepare_recurrent(a);
  grid.sync();
#endif
  recurrent_wide(a);
#else
  recurrent<CacheState>(a);
#endif
  kld_grid_sync(grid,trace,mark+2);
  projection_partials<4>(a.recurrent_output, a.output.weights, a.output.scales, a.output.zeros,
                         a.partials, kChannels, kHidden, kChannels/kKldSplitK);
  kld_grid_sync(grid,trace,mark+3);
  if constexpr (Finish) projection_finish(a.partials,a.result,kHidden,kChannels/kKldSplitK);
}

__global__ void fused_kda(KDAArgs a) {
  attention(a);
}
}  // namespace kld_kda

extern "C" int launch_kda(void* arguments, int device, void* stream_handle) {
  using namespace kld_kda;
  int sms = 0, active = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err != cudaSuccess) return err;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fused_kda, kBlock, 0);
  if (err != cudaSuccess) return err;
  const int blocks = sms * std::min(active, 2);
  if (blocks < kHeads) return cudaErrorInvalidConfiguration;
  void* params[] = {arguments};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fused_kda), blocks, kBlock,
                                     params, 0, reinterpret_cast<cudaStream_t>(stream_handle));
}

extern "C" int kld_projection_mma_layout() {
#if defined(KLD_INT4_DENSE)
  return 4;
#elif defined(KLD_MMA_WEIGHTS_AS_A) && defined(KLD_MMA_PREFETCH_QUAD)
  return 7;
#elif defined(KLD_MMA_WEIGHTS_AS_A) && defined(KLD_MMA_VECTOR_WEIGHT_ROWS)
  return 6;
#elif defined(KLD_PROJECTION_MMA) && defined(KLD_MMA_WEIGHTS_AS_A)
  return 5;
#elif defined(KLD_PROJECTION_MMA) && defined(KLD_TILE_MMA_PARAMETERS)
  return 3;
#elif defined(KLD_PROJECTION_MMA) && defined(KLD_INTERLEAVE_MMA)
  return 2;
#elif defined(KLD_PROJECTION_MMA)
  return 1;
#else
  return 0;
#endif
}

extern "C" int kld_split_k() { return kKldSplitK; }

extern "C" int kld_kda_prepare_words() {
#ifdef KLD_KDA_FUSED_PREPARE
  return kld_kda::kHeads+kld_kda::kChannels;
#else
  return 0;
#endif
}

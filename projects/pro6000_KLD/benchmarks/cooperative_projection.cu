#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "packed_bf16_math.cuh"
#include "packed_mma_math.cuh"
#ifdef KLD_INT4_DENSE
#include "packed_int4_math.cuh"

template <int InputGroup>
__device__ void projection_int4(const __nv_bfloat16* x, const unsigned char* w,
                               const __nv_bfloat16* scales, const __nv_bfloat16* biases,
                               float* partials, int k, int n, int splits) {
  const int groups_per_input = k/128;
  int inputs = 1;
  if constexpr (InputGroup > 0) inputs = n/InputGroup;
  auto* quantized = reinterpret_cast<KldInt4Group*>(partials+n*splits);
  kld_quantize_int4_groups(x,quantized,inputs*groups_per_input);
  cooperative_groups::this_grid().sync();
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32;
  const auto* weights = reinterpret_cast<const unsigned*>(w);
  for (int job = thread/32; job < n/8*splits; job += gridDim.x*blockDim.x/32) {
    const int tile = job/splits, split = job%splits;
    int input = 0;
    if constexpr (InputGroup > 0) input = tile*8/InputGroup;
    float2 sum = {};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int group = 2*split+i;
      const int index = tile*groups_per_input+group;
      const auto value = kld_int4_project_group(quantized[input*groups_per_input+group],
                                              weights+128*index,scales+8*index,biases+8*index);
      sum.x += value.x;
      sum.y += value.y;
    }
    if (lane < 4) {
      const int out = (tile*8+2*lane)*splits+split;
      partials[out] = sum.x;
      partials[out+splits] = sum.y;
    }
  }
}
#endif

using BF = __nv_bfloat16;
namespace cg = cooperative_groups;

#define CUDA(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while (0)

#ifdef KLD_PROJECTION_MMA
#ifdef KLD_MMA_WEIGHTS_AS_A
template <int InputGroup>
__device__ void projection_mma_rows(const BF* x, const unsigned char* w, const BF* scales,
                                    const BF* biases, float* partials, int k, int n, int splits) {
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32, row = lane/4, pair = lane%4;
  for (int job = thread/32; job < n/16*splits; job += gridDim.x*blockDim.x/32) {
    const int tile = job/splits, split = job%splits;
    const BF* input = x;
    if constexpr (InputGroup > 0) input += ((16*tile)/InputGroup)*k;
    const auto* x2 = reinterpret_cast<const uint32_t*>(input);
    const auto value = kld_project_weight_rows<true>(w,scales,biases,x2,k,tile,split);
    if (pair == 0) {
      const int out = (tile*16+row)*splits+split;
      partials[out] = value.x;
      partials[out+8*splits] = value.y;
    }
  }
}
#endif

template <int InputGroup>
__device__ void projection_mma(const BF* x, const unsigned char* w, const BF* scales,
                               const BF* zeros, float* partials, int k, int n, int splits) {
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int lane = threadIdx.x%32, pair = lane%4;
  for (int job = thread/32; job < n/8*splits; job += gridDim.x*blockDim.x/32) {
    const int tile = job/splits, split = job%splits;
    const BF* input = x;
    if constexpr (InputGroup > 0) input += ((8*tile)/InputGroup)*k;
    const auto* x2 = reinterpret_cast<const uint32_t*>(input);
    float d0=0, d1=0, d2=0, d3=0;
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int qgroup = split*2+group;
#ifdef KLD_TILE_MMA_PARAMETERS
      const int meta = (tile*(k/128)+qgroup)*8+lane/4;
      const auto scale = __nv_bfloat162(scales[meta],scales[meta]);
      const auto bias = __nv_bfloat162(zeros[meta],zeros[meta]);
#else
      const int meta = (tile*8+lane/4)*(k/128)+qgroup;
      const auto scale = __float2bfloat162_rn(__bfloat162float(scales[meta]));
      const auto bias = __float2bfloat162_rn(128.0f+__bfloat162float(zeros[meta]));
#endif
#ifdef KLD_DENSE_UNROLL2
      #pragma unroll 2
#else
      #pragma unroll
#endif
      for (int block = 0; block < 8; ++block) {
        const int chunk = qgroup*8+block;
        const unsigned packed = kld_weight_nibbles(w+(tile*(k/16)+chunk)*64,lane/4,pair);
        const auto* once = x2+chunk*8+pair;
        kld_mma_bf16(once[0],once[4],kld_dequant_pair(packed&255u,bias,scale),
                     kld_dequant_pair(packed>>8,bias,scale),d0,d1,d2,d3);
      }
    }
    if (lane < 4) {
      const int out = (tile*8+2*lane)*splits+split;
      partials[out] = d0;
      partials[out+splits] = d1;
    }
  }
}
#endif

template <int PairsPerLane, int InputGroup = 0>
__device__ void projection_partials(const BF* x, const unsigned char* w,
                                  const BF* scales, const BF* zeros,
                                  float* partials,
                                  int k, int n, int splits) {
#if defined(KLD_INT4_DENSE)
  projection_int4<InputGroup>(x,w,scales,zeros,partials,k,n,splits);
#elif defined(KLD_MMA_WEIGHTS_AS_A) && defined(KLD_PROJECTION_MMA)
  projection_mma_rows<InputGroup>(x,w,scales,zeros,partials,k,n,splits);
#elif defined(KLD_PROJECTION_MMA)
  projection_mma<InputGroup>(x,w,scales,zeros,partials,k,n,splits);
#else
  const int lane = threadIdx.x & 31;
  const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int grid_threads = gridDim.x * blockDim.x;
  for (int job = global_thread / 32; job < n * splits; job += grid_threads / 32) {
    const int col = job / splits, split = job % splits;
    const BF* input = x;
    if constexpr (InputGroup > 0) input += (col / InputGroup) * k;
    const int base = split * 128;
    float sum = 0;
    for (int pair = base + lane * PairsPerLane;
         pair < min(base + 128, k / 2); pair += 32 * PairsPerLane) {
      const int metadata = col * (k / 128) + pair / 64;
      const float scale = __bfloat162float(scales[metadata]);
      const float zero = __bfloat162float(zeros[metadata]);
      const auto bytes = w + col * (k / 2) + pair;
      unsigned int packed;
      if constexpr (PairsPerLane == 4) {
        packed = *reinterpret_cast<const unsigned int*>(bytes);
      } else {
        packed = *bytes;
      }
#ifdef KLD_BF16X2
      if constexpr (PairsPerLane == 4) {
        sum = kld_dot8_bf16(packed,input+2*pair,zero,scale,sum);
      } else {
#endif
      #pragma unroll
      for (int j = 0; j < PairsPerLane; ++j) {
        const auto weight = (packed >> (8 * j)) & 255u;
        const BF lo = __float2bfloat16((float(weight & 15) - zero) * scale);
        const BF hi = __float2bfloat16((float(weight >> 4) - zero) * scale);
        sum = fmaf(__bfloat162float(lo), __bfloat162float(input[2 * (pair + j)]), sum);
        sum = fmaf(__bfloat162float(hi), __bfloat162float(input[2 * (pair + j) + 1]), sum);
      }
#ifdef KLD_BF16X2
      }
#endif
    }
    for (int offset = 16; offset != 0; offset /= 2) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) partials[job] = sum;
  }
#endif
}

__device__ __forceinline__ BF projection_output(const float* partials, int column, int splits) {
  float sum = 0;
  for (int i = 0; i < splits; ++i) sum += partials[column * splits + i];
  return __float2bfloat16(sum);
}

__device__ void projection_finish(const float* partials, BF* result, int n, int splits) {
  const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int grid_threads = gridDim.x * blockDim.x;
  for (int col = global_thread; col < n; col += grid_threads) {
    result[col] = projection_output(partials,col,splits);
  }
}

template <int PairsPerLane>
__global__ void packed_projection(const BF* x, const unsigned char* w,
                                  const BF* scales, const BF* zeros,
                                  float* partials, BF* result,
                                  int k, int n, int splits) {
  projection_partials<PairsPerLane>(x, w, scales, zeros, partials, k, n, splits);
  cg::this_grid().sync();
  projection_finish(partials, result, n, splits);
}

#ifndef KLD_PROJECTION_DEVICE_ONLY
template <typename T>
T* to_device(const std::vector<T>& v) {
  T* p = nullptr;
  CUDA(cudaMalloc(&p, sizeof(T) * v.size()));
  CUDA(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
  return p;
}

template <int PairsPerLane>
void check_shape(int k, int n) {
  int splits = (k + 255) / 256;
  std::vector<BF> x(k), s(n*k/128), z(n*k/128), y(n);
  std::vector<unsigned char> w(n*k/2);
  for (int i = 0; i < k; ++i) x[i] = __float2bfloat16(float((13*i)%97-48)/128);
  for (size_t i = 0; i < s.size(); ++i) {
    s[i] = __float2bfloat16(float((19*i)%61+1)/4096);
    z[i] = __float2bfloat16(float((11*i)%16));
  }
  unsigned int rng = 439;
  for (auto& a : w) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    a = rng & 255;
  }
  auto dx = to_device(x), ds = to_device(s), dz = to_device(z), dy = to_device(y);
  auto dw = to_device(w);
  float* partial = nullptr;
  CUDA(cudaMalloc(&partial, sizeof(float)*n*splits));
  int sms = 0, active = 0;
  CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, packed_projection<PairsPerLane>, 256, 0));
  if (active < 1) exit(1);
  void* args[] = {&dx, &dw, &ds, &dz, &partial, &dy, &k, &n, &splits};
  auto launch = [&] {
    CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(packed_projection<PairsPerLane>),
                                     sms * std::min(active, 2), 256, args, 0, nullptr));
  };
  launch();
  CUDA(cudaMemcpy(y.data(), dy, sizeof(BF)*n, cudaMemcpyDeviceToHost));
  float max_error = 0, max_reference = 0;
  for (int col = 0; col < n; ++col) {
    float expected = 0;
    for (int i = 0; i < k; ++i) {
      const unsigned int byte = w[col * (k/2) + i/2];
      const float q = i%2 ? byte >> 4 : byte & 15;
      const int mi = col * (k/128) + i/128;
      const float dequantized = __bfloat162float(__float2bfloat16(
          (q - __bfloat162float(z[mi])) * __bfloat162float(s[mi])));
      expected = fmaf(dequantized, __bfloat162float(x[i]), expected);
    }
    expected = __bfloat162float(__float2bfloat16(expected));
    max_reference = std::max(max_reference, fabsf(expected));
    max_error = std::max(max_error, fabsf(expected - __bfloat162float(y[col])));
  }
  if (max_reference == 0 || max_error > max_reference * 0.008f) {
    fprintf(stderr, "k=%d n=%d max_error=%g max_ref=%g\n", k,n,max_error,max_reference);
    exit(1);
  }
  cudaEvent_t a, b;
  CUDA(cudaEventCreate(&a));
  CUDA(cudaEventCreate(&b));
  CUDA(cudaEventRecord(a));
  for (int i = 0; i < 200; ++i) launch();
  CUDA(cudaEventRecord(b));
  CUDA(cudaEventSynchronize(b));
  float millis = 0;
  CUDA(cudaEventElapsedTime(&millis, a, b));
  printf("k=%d n=%d pairs_per_lane=%d launches_per_projection=1 blocks=%d max_error=%g max_ref=%g mean_us=%.3f\n",
         k,n,PairsPerLane,sms*std::min(active,2),max_error,max_reference,1000*millis/200);
  CUDA(cudaEventDestroy(a)); CUDA(cudaEventDestroy(b));
  CUDA(cudaFree(dx)); CUDA(cudaFree(dw)); CUDA(cudaFree(ds)); CUDA(cudaFree(dz));
  CUDA(cudaFree(dy)); CUDA(cudaFree(partial));
}

int main() {
  check_shape<1>(2304, 4096);
  check_shape<4>(2304, 4096);
  check_shape<1>(2304, 4096 * 4);  // merged KDA q/k/v/g
  check_shape<4>(2304, 4096 * 4);
  check_shape<1>(4096, 2304);
  check_shape<4>(4096, 2304);
}
#endif

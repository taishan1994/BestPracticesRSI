// Packed INT8 high + bit-plane 3-bit residual streaming/dequant probe.
// Diagnostic only: checks bitwise dequant and measures packed read bandwidth.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int TILE_K = 128;
constexpr int TILE_M = 128;
constexpr int THREADS = 128;
constexpr int PLANE_BYTES = 16;
constexpr int PACKED_STRIDE = 3 * PLANE_BYTES;  // 48 bytes per (block, m)

__device__ __forceinline__ int sign_extend3(int code) {
  return code >= 4 ? code - 8 : code;
}

__device__ __forceinline__ float dequant_scalar(int8_t hi, int lo, float s, float rs) {
  return __fadd_rn(__fmul_rn(static_cast<float>(hi), s),
                   __fmul_rn(static_cast<float>(lo), rs));
}

__device__ __forceinline__ float block_reduce(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  __shared__ float warp_sums[THREADS / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = value;
  __syncthreads();
  value = (threadIdx.x < THREADS / 32) ? warp_sums[threadIdx.x] : 0.0f;
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffu, value, offset);
    }
  }
  return value;
}

// Shared residual layout: slo3[plane][word][m]. Threads in a warp share the
// same k, so their (plane, word) indices match and m maps to consecutive banks.
__device__ __forceinline__ void load_tile_rb3(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo3,
    const float* __restrict__ scale,
    int k0, int m0, int M, int scale_row, int64_t packed_block_base,
    int8_t shi[TILE_K][TILE_M], uint32_t slo3[3][4][TILE_M],
    float sscale[TILE_M]) {
  const int t = threadIdx.x;
  constexpr int kHiVectors = (TILE_K * TILE_M) / (THREADS * 16);
  static_assert(kHiVectors == 8);
  #pragma unroll
  for (int i = 0; i < kHiVectors; ++i) {
    const int linear = i * THREADS * 16 + t * 16;
    const int row = linear / TILE_M;
    const int col = linear % TILE_M;
    const uint4 value = *reinterpret_cast<const uint4*>(
        hi + static_cast<int64_t>(k0 + row) * M + m0 + col);
    *reinterpret_cast<uint4*>(&shi[row][col]) = value;
  }
  constexpr int kLoVectors = (TILE_M * 3);
  static_assert(kLoVectors == 384);
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int linear = i * THREADS + t;
    const int m = linear / 3;
    const int plane = linear % 3;
    const uint4 value = *reinterpret_cast<const uint4*>(
        lo3 + packed_block_base + static_cast<int64_t>(m0 + m) * PACKED_STRIDE
            + plane * PLANE_BYTES);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&value);
    slo3[plane][0][m] = words[0];
    slo3[plane][1][m] = words[1];
    slo3[plane][2][m] = words[2];
    slo3[plane][3][m] = words[3];
  }
  sscale[t] = scale[static_cast<int64_t>(scale_row) * M + m0 + t];
  __syncthreads();
}

// HI tile [K,M] int8, LO3 bit planes [K/128,M,48] uint8, SCALE [K/128,M] fp32.
__global__ void dequant_rb3_write_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo3,
    const float* __restrict__ scale, __nv_bfloat16* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint32_t slo3[3][4][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int64_t block_base =
      (static_cast<int64_t>(blockIdx.x) * M) * PACKED_STRIDE;
  load_tile_rb3(hi, lo3, scale, k0, m0, M, blockIdx.x, block_base,
                shi, slo3, sscale);

  const int m = threadIdx.x;
  const float s = sscale[m];
  const float rs = __fdiv_rn(s, 6.0f);
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t p0 = slo3[0][w][m];
    const uint32_t p1 = slo3[1][w][m];
    const uint32_t p2 = slo3[2][w][m];
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
      const int k = w * 32 + b;
      const int code = sign_extend3(static_cast<int>(((p0 >> b) & 1u)
          | (((p1 >> b) & 1u) << 1) | (((p2 >> b) & 1u) << 2)));
      const float value = dequant_scalar(shi[k][m], code, s, rs);
      out[static_cast<int64_t>(k0 + k) * M + m0 + m] = __float2bfloat16(value);
    }
  }
}

__global__ void dequant_rb3_sum_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo3,
    const float* __restrict__ scale, float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint32_t slo3[3][4][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  const int64_t block_base =
      ((expert * gridDim.x + blockIdx.x) * M) * PACKED_STRIDE;
  load_tile_rb3(hi + expert * K * M, lo3, scale + expert * (K / TILE_K) * M,
                k0, m0, M, blockIdx.x, block_base, shi, slo3, sscale);

  const int m = threadIdx.x;
  const float s = sscale[m];
  const float rs = __fdiv_rn(s, 6.0f);
  float sum = 0.0f;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t p0 = slo3[0][w][m];
    const uint32_t p1 = slo3[1][w][m];
    const uint32_t p2 = slo3[2][w][m];
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
      const int k = w * 32 + b;
      const int code = sign_extend3(static_cast<int>(((p0 >> b) & 1u)
          | (((p1 >> b) & 1u) << 1) | (((p2 >> b) & 1u) << 2)));
      sum += dequant_scalar(shi[k][m], code, s, rs);
    }
  }
  sum = block_reduce(sum);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
  }
}

// Same global->SMEM traffic and SMEM reads, but only integer accumulation.
__global__ void read_rb3_sum_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo3,
    const float* __restrict__ scale, float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint32_t slo3[3][4][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  const int64_t block_base =
      ((expert * gridDim.x + blockIdx.x) * M) * PACKED_STRIDE;
  load_tile_rb3(hi + expert * K * M, lo3, scale + expert * (K / TILE_K) * M,
                k0, m0, M, blockIdx.x, block_base, shi, slo3, sscale);

  const int m = threadIdx.x;
  int sum = 0;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    sum += static_cast<int>(slo3[0][w][m]);
    sum += static_cast<int>(slo3[1][w][m]);
    sum += static_cast<int>(slo3[2][w][m]);
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
      sum += static_cast<int>(shi[w * 32 + b][m]);
    }
  }
  float value = static_cast<float>(sum) + sscale[m];
  value = block_reduce(value);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = value;
  }
}

__device__ __forceinline__ void load_tile_high(
    const int8_t* __restrict__ hi, const float* __restrict__ scale,
    int k0, int m0, int M, int scale_row,
    int8_t shi[TILE_K][TILE_M], float sscale[TILE_M]) {
  const int t = threadIdx.x;
  constexpr int kHiVectors = (TILE_K * TILE_M) / (THREADS * 16);
  #pragma unroll
  for (int i = 0; i < kHiVectors; ++i) {
    const int linear = i * THREADS * 16 + t * 16;
    const int row = linear / TILE_M;
    const int col = linear % TILE_M;
    const uint4 value = *reinterpret_cast<const uint4*>(
        hi + static_cast<int64_t>(k0 + row) * M + m0 + col);
    *reinterpret_cast<uint4*>(&shi[row][col]) = value;
  }
  sscale[t] = scale[static_cast<int64_t>(scale_row) * M + m0 + t];
  __syncthreads();
}

__global__ void dequant_high_sum_kernel(
    const int8_t* __restrict__ hi, const float* __restrict__ scale,
    float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  load_tile_high(hi + expert * K * M, scale + expert * (K / TILE_K) * M,
                 k0, m0, M, blockIdx.x, shi, sscale);
  const int m = threadIdx.x;
  const float s = sscale[m];
  float sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < TILE_K; ++k) {
    sum = __fadd_rn(sum, __fmul_rn(static_cast<float>(shi[k][m]), s));
  }
  sum = block_reduce(sum);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
  }
}

__global__ void read_high_sum_kernel(
    const int8_t* __restrict__ hi, const float* __restrict__ scale,
    float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  load_tile_high(hi + expert * K * M, scale + expert * (K / TILE_K) * M,
                 k0, m0, M, blockIdx.x, shi, sscale);
  const int m = threadIdx.x;
  int sum = 0;
  #pragma unroll
  for (int k = 0; k < TILE_K; ++k) {
    sum += static_cast<int>(shi[k][m]);
  }
  float value = static_cast<float>(sum) + sscale[m];
  value = block_reduce(value);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = value;
  }
}

void check_rb3(const torch::Tensor& hi, const torch::Tensor& lo3,
               const torch::Tensor& scale, int64_t M, int64_t K) {
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar);
  TORCH_CHECK(lo3.is_cuda() && lo3.is_contiguous() && lo3.scalar_type() == at::kByte);
  TORCH_CHECK(scale.is_cuda() && scale.is_contiguous() && scale.scalar_type() == at::kFloat);
  TORCH_CHECK(hi.dim() == 2 && hi.size(0) == K && hi.size(1) == M);
  TORCH_CHECK(lo3.dim() == 3 && lo3.size(0) == K / 128 && lo3.size(1) == M
              && lo3.size(2) == 48);
  TORCH_CHECK(scale.dim() == 2 && scale.size(0) == K / 128 && scale.size(1) == M);
  TORCH_CHECK(K % 128 == 0 && M % TILE_M == 0 && K % TILE_K == 0);
}

void check_high(const torch::Tensor& hi, const torch::Tensor& scale,
                int64_t M, int64_t K) {
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar);
  TORCH_CHECK(scale.is_cuda() && scale.is_contiguous() && scale.scalar_type() == at::kFloat);
  TORCH_CHECK(hi.dim() == 2 && hi.size(0) == K && hi.size(1) == M);
  TORCH_CHECK(scale.dim() == 2 && scale.size(0) == K / 128 && scale.size(1) == M);
  TORCH_CHECK(K % 128 == 0 && M % TILE_M == 0 && K % TILE_K == 0);
}

}  // namespace

torch::Tensor dequant_rb3_write(
    const torch::Tensor& hi, const torch::Tensor& lo3,
    const torch::Tensor& scale) {
  const c10::cuda::CUDAGuard guard(hi.device());
  const int64_t K = hi.size(0), M = hi.size(1);
  check_rb3(hi, lo3, scale, M, K);
  auto out = torch::empty({K, M}, hi.options().dtype(at::kBFloat16));
  const dim3 grid(K / TILE_K, M / TILE_M);
  dequant_rb3_write_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo3.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_rb3_dequant(const torch::Tensor& hi, const torch::Tensor& lo3,
                                const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(lo3.is_contiguous() && lo3.scalar_type() == at::kByte
              && lo3.sizes() == std::vector<int64_t>({experts, K / 128, M, 48}));
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  dequant_rb3_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo3.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      out.data_ptr<float>(), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_rb3_read(const torch::Tensor& hi, const torch::Tensor& lo3,
                             const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(lo3.is_contiguous() && lo3.scalar_type() == at::kByte
              && lo3.sizes() == std::vector<int64_t>({experts, K / 128, M, 48}));
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  read_rb3_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo3.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      out.data_ptr<float>(), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_high_dequant(const torch::Tensor& hi,
                                 const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  dequant_high_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), scale.data_ptr<float>(), out.data_ptr<float>(),
      static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_high_read(const torch::Tensor& hi,
                              const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  read_high_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), scale.data_ptr<float>(), out.data_ptr<float>(),
      static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant_rb3_write", &dequant_rb3_write,
        "Dequantize packed INT8+3bit bit planes to BF16 [K,M]");
  m.def("bench_rb3_dequant", &bench_rb3_dequant,
        "Streaming rb3 dequant sum over experts");
  m.def("bench_rb3_read", &bench_rb3_read,
        "Streaming rb3 packed read sum over experts");
  m.def("bench_high_dequant", &bench_high_dequant,
        "Streaming INT8-only dequant sum over experts");
  m.def("bench_high_read", &bench_high_read,
        "Streaming INT8-only read sum over experts");
}

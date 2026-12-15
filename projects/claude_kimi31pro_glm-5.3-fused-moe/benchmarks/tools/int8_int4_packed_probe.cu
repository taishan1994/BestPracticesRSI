// Packed INT8 high + packed INT4 residual streaming/dequant probe.
// Diagnostic only: measures packed read bandwidth and dequant ALU cost.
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

__device__ __forceinline__ int sign_extend4(int nibble) {
  return nibble >= 8 ? nibble - 16 : nibble;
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

__device__ __forceinline__ void load_tile(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo,
    const float* __restrict__ scale,
    int k0, int m0, int M, int scale_row,
    int8_t shi[TILE_K][TILE_M], uint8_t slo[TILE_K / 2][TILE_M],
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
  constexpr int kLoVectors = (TILE_K / 2 * TILE_M) / (THREADS * 16);
  static_assert(kLoVectors == 4);
  #pragma unroll
  for (int i = 0; i < kLoVectors; ++i) {
    const int linear = i * THREADS * 16 + t * 16;
    const int row = linear / TILE_M;
    const int col = linear % TILE_M;
    const uint4 value = *reinterpret_cast<const uint4*>(
        lo + static_cast<int64_t>(k0 / 2 + row) * M + m0 + col);
    *reinterpret_cast<uint4*>(&slo[row][col]) = value;
  }
  sscale[t] = scale[static_cast<int64_t>(scale_row) * M + m0 + t];
  __syncthreads();
}

// HI tile [K,M] int8, LO packed [K/2,M] uint8, SCALE [K/128,M] fp32.
// OUT is [K,M] bf16 and compared bitwise with the PyTorch reference.
__global__ void dequant_write_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo,
    const float* __restrict__ scale, __nv_bfloat16* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint8_t slo[TILE_K / 2][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  load_tile(hi, lo, scale, k0, m0, M, blockIdx.x,
            shi, slo, sscale);

  const int mg = threadIdx.x & 31;
  const int kg = threadIdx.x >> 5;
  const int m = mg * 4;
  const float4 s = *reinterpret_cast<const float4*>(&sscale[m]);
  const float4 rs = make_float4(__fdiv_rn(s.x, 14.0f), __fdiv_rn(s.y, 14.0f),
                                __fdiv_rn(s.z, 14.0f), __fdiv_rn(s.w, 14.0f));
  #pragma unroll
  for (int j = kg; j < TILE_K / 2; j += 4) {
    const int h0 = *reinterpret_cast<const int*>(&shi[2 * j][m]);
    const int h1 = *reinterpret_cast<const int*>(&shi[2 * j + 1][m]);
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(&slo[j][m]);
    float values[2][4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int byte = (packed >> (8 * b)) & 0xFF;
      const int lo0 = sign_extend4(byte & 0xF);
      const int lo1 = sign_extend4((byte >> 4) & 0xF);
      const int8_t hi0 = static_cast<int8_t>((h0 >> (8 * b)) & 0xFF);
      const int8_t hi1 = static_cast<int8_t>((h1 >> (8 * b)) & 0xFF);
      const float scale_b = (b == 0) ? s.x : (b == 1) ? s.y : (b == 2) ? s.z : s.w;
      const float rs_b = (b == 0) ? rs.x : (b == 1) ? rs.y : (b == 2) ? rs.z : rs.w;
      values[0][b] = dequant_scalar(hi0, lo0, scale_b, rs_b);
      values[1][b] = dequant_scalar(hi1, lo1, scale_b, rs_b);
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      out[static_cast<int64_t>(k0 + 2 * j) * M + m0 + m + b] =
          __float2bfloat16(values[0][b]);
      out[static_cast<int64_t>(k0 + 2 * j + 1) * M + m0 + m + b] =
          __float2bfloat16(values[1][b]);
    }
  }
}

__global__ void dequant_sum_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo,
    const float* __restrict__ scale, float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint8_t slo[TILE_K / 2][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  load_tile(hi + expert * K * M, lo + expert * (K / 2) * M,
            scale + expert * (K / 128) * M, k0, m0, M, blockIdx.x,
            shi, slo, sscale);

  const int mg = threadIdx.x & 31;
  const int kg = threadIdx.x >> 5;
  const int m = mg * 4;
  const float4 s = *reinterpret_cast<const float4*>(&sscale[m]);
  const float4 rs = make_float4(__fdiv_rn(s.x, 14.0f), __fdiv_rn(s.y, 14.0f),
                                __fdiv_rn(s.z, 14.0f), __fdiv_rn(s.w, 14.0f));
  float sum = 0.0f;
  #pragma unroll
  for (int j = kg; j < TILE_K / 2; j += 4) {
    const int h0 = *reinterpret_cast<const int*>(&shi[2 * j][m]);
    const int h1 = *reinterpret_cast<const int*>(&shi[2 * j + 1][m]);
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(&slo[j][m]);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int byte = (packed >> (8 * b)) & 0xFF;
      const int lo0 = sign_extend4(byte & 0xF);
      const int lo1 = sign_extend4((byte >> 4) & 0xF);
      const int8_t hi0 = static_cast<int8_t>((h0 >> (8 * b)) & 0xFF);
      const int8_t hi1 = static_cast<int8_t>((h1 >> (8 * b)) & 0xFF);
      const float scale_b = (b == 0) ? s.x : (b == 1) ? s.y : (b == 2) ? s.z : s.w;
      const float rs_b = (b == 0) ? rs.x : (b == 1) ? rs.y : (b == 2) ? rs.z : rs.w;
      sum += dequant_scalar(hi0, lo0, scale_b, rs_b);
      sum += dequant_scalar(hi1, lo1, scale_b, rs_b);
    }
  }
  sum = block_reduce(sum);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
  }
}

// Same global->SMEM traffic and SMEM reads, but only integer accumulation.
__global__ void read_sum_kernel(
    const int8_t* __restrict__ hi, const uint8_t* __restrict__ lo,
    const float* __restrict__ scale, float* __restrict__ out, int M) {
  __shared__ int8_t shi[TILE_K][TILE_M];
  __shared__ uint8_t slo[TILE_K / 2][TILE_M];
  __shared__ float sscale[TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int K = gridDim.x * TILE_K;
  const int64_t expert = blockIdx.z;
  load_tile(hi + expert * K * M, lo + expert * (K / 2) * M,
            scale + expert * (K / 128) * M, k0, m0, M, blockIdx.x,
            shi, slo, sscale);

  const int mg = threadIdx.x & 31;
  const int kg = threadIdx.x >> 5;
  const int m = mg * 4;
  int sum = 0;
  #pragma unroll
  for (int j = kg; j < TILE_K / 2; j += 4) {
    sum += *reinterpret_cast<const int*>(&shi[2 * j][m]);
    sum += *reinterpret_cast<const int*>(&shi[2 * j + 1][m]);
    sum += static_cast<int>(*reinterpret_cast<const uint32_t*>(&slo[j][m]));
  }
  float value = static_cast<float>(sum) + sscale[m];
  value = block_reduce(value);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = value;
  }
}

__global__ void bf16_read_kernel(
    const __nv_bfloat16* __restrict__ input, float* __restrict__ out,
    int M, int K) {
  __shared__ __nv_bfloat16 tile[TILE_K][TILE_M];
  const int k0 = blockIdx.x * TILE_K;
  const int m0 = blockIdx.y * TILE_M;
  const int t = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < (TILE_K * TILE_M * 2) / (THREADS * 16); ++i) {
    const int linear_bytes = i * THREADS * 16 + t * 16;
    const int element = linear_bytes / 2;
    const int row = element / TILE_M;
    const int col = element % TILE_M;
    const uint4 value = *reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(blockIdx.z) * M * K
        + static_cast<int64_t>(k0 + row) * M + m0 + col);
    *reinterpret_cast<uint4*>(&tile[row][col]) = value;
  }
  __syncthreads();
  float sum = 0.0f;
  for (int index = t; index < TILE_K * TILE_M; index += THREADS) {
    sum += __bfloat162float(tile[index / TILE_M][index % TILE_M]);
  }
  sum = block_reduce(sum);
  if (threadIdx.x == 0) {
    out[static_cast<int64_t>(blockIdx.z) * gridDim.x * gridDim.y +
        static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
  }
}

void check_inputs(const torch::Tensor& hi, const torch::Tensor& lo,
                  const torch::Tensor& scale, int64_t M, int64_t K) {
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar);
  TORCH_CHECK(lo.is_cuda() && lo.is_contiguous() && lo.scalar_type() == at::kByte);
  TORCH_CHECK(scale.is_cuda() && scale.is_contiguous() && scale.scalar_type() == at::kFloat);
  TORCH_CHECK(hi.dim() == 2 && hi.size(0) == K && hi.size(1) == M);
  TORCH_CHECK(lo.dim() == 2 && lo.size(0) == K / 2 && lo.size(1) == M);
  TORCH_CHECK(scale.dim() == 2 && scale.size(0) == K / 128 && scale.size(1) == M);
  TORCH_CHECK(K % 128 == 0 && M % TILE_M == 0 && K % TILE_K == 0);
}

}  // namespace

torch::Tensor dequant_write(
    const torch::Tensor& hi, const torch::Tensor& lo,
    const torch::Tensor& scale) {
  const c10::cuda::CUDAGuard guard(hi.device());
  const int64_t K = hi.size(0), M = hi.size(1);
  check_inputs(hi, lo, scale, M, K);
  auto out = torch::empty({K, M}, hi.options().dtype(at::kBFloat16));
  const dim3 grid(K / TILE_K, M / TILE_M);
  dequant_write_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_dequant(const torch::Tensor& hi, const torch::Tensor& lo,
                            const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(lo.is_contiguous() && lo.scalar_type() == at::kByte
              && lo.sizes() == std::vector<int64_t>({experts, K / 2, M}));
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  dequant_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      out.data_ptr<float>(), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_read(const torch::Tensor& hi, const torch::Tensor& lo,
                         const torch::Tensor& scale, int64_t experts) {
  const c10::cuda::CUDAGuard guard(hi.device());
  TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == at::kChar
              && hi.dim() == 3 && hi.size(0) == experts);
  const int64_t K = hi.size(1), M = hi.size(2);
  TORCH_CHECK(lo.is_contiguous() && lo.scalar_type() == at::kByte
              && lo.sizes() == std::vector<int64_t>({experts, K / 2, M}));
  TORCH_CHECK(scale.is_contiguous() && scale.scalar_type() == at::kFloat
              && scale.sizes() == std::vector<int64_t>({experts, K / 128, M}));
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          hi.options().dtype(at::kFloat));
  read_sum_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hi.data_ptr<int8_t>(), lo.data_ptr<uint8_t>(), scale.data_ptr<float>(),
      out.data_ptr<float>(), static_cast<int>(M));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor bench_bf16(const torch::Tensor& input, int64_t experts) {
  const c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.is_cuda() && input.is_contiguous()
              && input.scalar_type() == at::kBFloat16
              && input.dim() == 3 && input.size(0) == experts);
  const int64_t M = input.size(1), K = input.size(2);
  TORCH_CHECK(K % TILE_K == 0 && M % TILE_M == 0);
  const dim3 grid(K / TILE_K, M / TILE_M, experts);
  auto out = torch::empty({experts * grid.x * grid.y},
                          input.options().dtype(at::kFloat));
  bf16_read_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
      out.data_ptr<float>(), static_cast<int>(M), static_cast<int>(K));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant_write", &dequant_write, "Dequantize packed INT8+INT4 to BF16 [K,M]");
  m.def("bench_dequant", &bench_dequant, "Streaming dequant sum over experts");
  m.def("bench_read", &bench_read, "Streaming packed read sum over experts");
  m.def("bench_bf16", &bench_bf16, "Streaming BF16 read sum over experts");
}

// R16 piecewise GEMM prototype: raw BF16 weights, FP32 WMMA accumulators.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>

namespace {
constexpr int H = 4096, I = 2048, THREADS = 128;
namespace mma = nvcuda::wmma;

__global__ void valid_mask(const int32_t* counts, bool* valid, int A, int M) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int a = blockIdx.y;
  if (a < A && r < M) valid[a * M + r] = r < counts[a];
}

// One block: expert x (16 route rows) x (64 gate/up columns), four warps.
// Each warp computes an independent 16x16 output tile. No warp races on a
// WMMA fragment or output staging buffer; all tiles use synchronized inputs.
__global__ void __launch_bounds__(THREADS) gate_up_wmma(
    const __nv_bfloat16* x, const __nv_bfloat16* w1,
    const int64_t* source_flat, const bool* valid,
    __nv_bfloat16* gu, int K) {
  const int owner = blockIdx.x / (2 * I / 64);
  const int n0 = (blockIdx.x % (2 * I / 64)) * 64;
  const int warp = threadIdx.x / 32;
  __shared__ int local_rows[16];
  if (threadIdx.x < 16) {
    const int64_t source = source_flat[owner * 16 + threadIdx.x];
    local_rows[threadIdx.x] = valid[owner * 16 + threadIdx.x] ? source / K : -1;
  }
  __shared__ __align__(16) __nv_bfloat16 a[256];
  __shared__ __align__(16) __nv_bfloat16 b[4][256];
  mma::fragment<mma::accumulator, 16, 16, 16, float> acc;
  mma::fill_fragment(acc, 0.0f);
  __syncthreads();
  for (int k = 0; k < H; k += 16) {
    for (int j = threadIdx.x; j < 256; j += THREADS) {
      int r = j / 16, c = j % 16, token = local_rows[r];
      // Zero padding at the input boundary, not a fake valid route index.
      a[j] = token < 0 ? __float2bfloat16(0.0f) : x[int64_t(token) * H + k + c];
    }
    // Raw [N,K] w1 is a column-major [K,N] WMMA operand, leading dimension H.
    for (int j = threadIdx.x % 32; j < 256; j += 32)
      b[warp][j] = w1[(int64_t(blockIdx.y) * 2 * I + n0 + warp * 16 + j / 16) * H + k + j % 16];
    __syncthreads();
    mma::fragment<mma::matrix_a, 16, 16, 16, __nv_bfloat16, mma::row_major> af;
    mma::fragment<mma::matrix_b, 16, 16, 16, __nv_bfloat16, mma::col_major> bf;
    mma::load_matrix_sync(af, a, 16);
    mma::load_matrix_sync(bf, b[warp], 16);
    mma::mma_sync(acc, af, bf, acc);
    __syncthreads();
  }
  __shared__ __align__(16) float output[4][256];
  mma::store_matrix_sync(output[warp], acc, 16, mma::mem_row_major);
  __syncthreads();
  // 128 threads write four distinct 16x16 output tiles.
  for (int j = threadIdx.x; j < 1024; j += THREADS) {
    int w = j / 256, r = (j % 256) / 16;
    if (local_rows[r] >= 0)
      gu[(int64_t(owner) * 16 + r) * 2 * I + n0 + w * 16 + j % 16] =
          __float2bfloat16(output[w][j % 256]);
  }
}

__global__ void swiglu_shared(const __nv_bfloat16* gu, __nv_bfloat16* hidden) {
  __shared__ __nv_bfloat16 values[I];
  for (int j = threadIdx.x; j < I; j += THREADS) {
    float g = __bfloat162float(gu[int64_t(blockIdx.x) * 2 * I + j]);
    float u = __bfloat162float(gu[int64_t(blockIdx.x) * 2 * I + I + j]);
    values[j] = __float2bfloat16(g * u / (1.0f + expf(-g)));
  }
  __syncthreads();
  for (int j = threadIdx.x; j < I; j += THREADS)
    hidden[int64_t(blockIdx.x) * I + j] = values[j];
}

// One block: expert x (16 padded route rows) x (64 H columns).
// Only initialized/zero-padded hidden rows enter the down WMMA.
__global__ void __launch_bounds__(THREADS) down_wmma(
    const __nv_bfloat16* hidden, const __nv_bfloat16* w2,
    __nv_bfloat16* down) {
  const int owner = blockIdx.x / (H / 64);
  const int n0 = (blockIdx.x % (H / 64)) * 64;
  const int warp = threadIdx.x / 32;
  __shared__ __align__(16) __nv_bfloat16 a[256];
  __shared__ __align__(16) __nv_bfloat16 b[4][256];
  mma::fragment<mma::accumulator, 16, 16, 16, float> acc;
  mma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < I; k += 16) {
    for (int j = threadIdx.x; j < 256; j += THREADS)
      a[j] = hidden[int64_t(owner) * 16 * I + (j / 16) * I + k + j % 16];
    // Raw [K,N] w2 is again a column-major WMMA operand, leading dimension I.
    for (int j = threadIdx.x % 32; j < 256; j += 32)
      b[warp][j] = w2[(int64_t(blockIdx.y) * H + n0 + warp * 16 + j / 16) * I + k + j % 16];
    __syncthreads();
    mma::fragment<mma::matrix_a, 16, 16, 16, __nv_bfloat16, mma::row_major> af;
    mma::fragment<mma::matrix_b, 16, 16, 16, __nv_bfloat16, mma::col_major> bf;
    mma::load_matrix_sync(af, a, 16);
    mma::load_matrix_sync(bf, b[warp], 16);
    mma::mma_sync(acc, af, bf, acc);
    __syncthreads();
  }
  __shared__ __align__(16) float output[4][256];
  mma::store_matrix_sync(output[warp], acc, 16, mma::mem_row_major);
  __syncthreads();
  for (int j = threadIdx.x; j < 1024; j += THREADS) {
    int w = j / 256, r = (j % 256) / 16;
    down[(int64_t(owner) * 16 + r) * H + n0 + w * 16 + j % 16] =
        __float2bfloat16(output[w][j % 256]);
  }
}

__global__ void scatter_weighted(const __nv_bfloat16* down,
    const int64_t* source_flat, const __nv_bfloat16* route_weight,
    const bool* valid, float* out, int64_t n, int H, int K) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t source = source_flat[i / H];
  if (!valid[i / H]) return;
  atomicAdd(out + (source / K) * H + i % H,
      __bfloat162float(down[i]) * __bfloat162float(route_weight[source]));
}

} // namespace

// A column-major WMMA B fragment requires (K within lane-row, N in next
// 16-element group). The following addresses correspond to [k + 16*n].
// Directly visible layout unit is tested from the primitive caller.
#define LAUNCH() C10_CUDA_KERNEL_LAUNCH_CHECK()

void r16_gate_up(torch::Tensor x, torch::Tensor w1, torch::Tensor source,
    torch::Tensor valid, torch::Tensor gu, int64_t experts, int64_t k) {
  dim3 grid((source.numel() / 16) * (2 * I / 64), experts);
  gate_up_wmma<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w1.data_ptr(),
      source.data_ptr<int64_t>(), valid.data_ptr<bool>(),
      (__nv_bfloat16*)gu.data_ptr(), k);
  LAUNCH();
}
void r16_swiglu(torch::Tensor gu, torch::Tensor hidden) {
  swiglu_shared<<<hidden.numel() / I, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)gu.data_ptr(), (__nv_bfloat16*)hidden.data_ptr());
}
void r16_down(torch::Tensor hidden, torch::Tensor w2, torch::Tensor down,
    int64_t experts) {
  dim3 grid((hidden.numel() / (16 * I)) * (H / 64), experts);
  down_wmma<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)hidden.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
      (__nv_bfloat16*)down.data_ptr());
}
void r16_scatter(torch::Tensor down, torch::Tensor source, torch::Tensor weights,
    torch::Tensor valid, torch::Tensor out, int64_t k) {
  auto n = down.numel();
  scatter_weighted<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)down.data_ptr(), source.data_ptr<int64_t>(),
      (const __nv_bfloat16*)weights.data_ptr(), valid.data_ptr<bool>(),
      out.data_ptr<float>(), n, down.size(-1), k);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_up", &r16_gate_up);
  m.def("swiglu", &r16_swiglu);
  m.def("down", &r16_down);
  m.def("scatter", &r16_scatter);
}

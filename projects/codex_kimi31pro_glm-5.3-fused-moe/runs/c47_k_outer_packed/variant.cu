#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <mma.h>

using BF16 = __nv_bfloat16;
using namespace nvcuda;

namespace c47_isolated {
constexpr int LANES = 32;
constexpr int WARPS = 8;
constexpr int FEATURES = WARPS * 16;
constexpr int K_STAGE = 64;

// All warps participate in staging even if their feature tail is inactive.
// B is consumed as [K,N], matching a row-major WMMA matrix-B fragment.
template <bool PackedB>
__global__ __launch_bounds__(256) void matrix_kernel(
    const BF16* x, const BF16* w, BF16* y, int rows, int width, int reduction) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int feature0 = blockIdx.x * FEATURES + warp * 16;
  const BF16* block_w = w + blockIdx.x * FEATURES * reduction;
  __shared__ BF16 a_tile[16][K_STAGE];
  __shared__ BF16 b_tile[K_STAGE][FEATURES];
  __shared__ float results[WARPS][16][16];

  for (int row0 = 0; row0 < rows; row0 += 16) {
    const int actual = min(16, rows - row0);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int base = 0; base < reduction; base += K_STAGE) {
      __syncthreads();
      for (int i = threadIdx.x; i < 16 * K_STAGE; i += 256) {
        const int r = i / K_STAGE, k = i % K_STAGE;
        BF16 value = __float2bfloat16(0.0f);
        if (r < actual && base + k < reduction)
          value = x[(row0 + r) * reduction + base + k];
        a_tile[r][k] = value;
      }
      if constexpr (!PackedB) {
        for (int i = threadIdx.x; i < FEATURES * K_STAGE; i += 256) {
          const int k = i / FEATURES, f = i % FEATURES;
          BF16 value = __float2bfloat16(0.0f);
          if (blockIdx.x * FEATURES + f < width && base + k < reduction)
            value = __ldg(block_w + f * reduction + base + k);
          b_tile[k][f] = value;
        }
      }
      __syncthreads();
      if (feature0 < width) {
#pragma unroll
        for (int kk = 0; kk < K_STAGE; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> b;
          wmma::load_matrix_sync(a, &a_tile[0][kk], K_STAGE);
          if constexpr (PackedB) {
            const int nblock = warp;
            const int kblock = base / 16 + kk / 16;
            wmma::load_matrix_sync(
                b, block_w + (nblock * (reduction / 16) + kblock) * 256, 16);
          } else {
            wmma::load_matrix_sync(b, &b_tile[kk][warp * 16], FEATURES);
          }
          wmma::mma_sync(acc, a, b, acc);
        }
      }
    }
    if (feature0 < width) {
      wmma::store_matrix_sync(&results[warp][0][0], acc, 16, wmma::mem_row_major);
      __syncwarp();
      for (int i = lane; i < actual * 16; i += LANES) {
        const int r = i / 16, c = i % 16;
        if (feature0 + c < width)
          y[(row0 + r) * width + feature0 + c] =
              __float2bfloat16(results[warp][r][c]);
      }
    }
  }
}

torch::Tensor cublas_gemm(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.dtype() == torch::kBFloat16 &&
                  x.dtype() == w.dtype() && x.dim() == 2 && w.dim() == 2 &&
                  x.size(1) == w.size(1) && x.is_contiguous() && w.is_contiguous(),
              "expected contiguous BF16 [M,K] and [N,K]");
  auto y = torch::empty({x.size(0), w.size(0)}, x.options());
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, w.size(0), x.size(0), x.size(1), &alpha,
      w.data_ptr(), CUDA_R_16BF, x.size(1), x.data_ptr(), CUDA_R_16BF, x.size(1),
      &beta, y.data_ptr(), CUDA_R_16BF, w.size(0), CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM: ", int(status));
  return y;
}

template <bool PackedB>
torch::Tensor run_matrix(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.dtype() == torch::kBFloat16 &&
                  x.dtype() == w.dtype() && x.dim() == 2 && w.dim() == 2 &&
                  x.is_contiguous() && w.is_contiguous(),
              "expected contiguous BF16 rank-2 tensors");
  TORCH_CHECK(x.size(1) % 16 == 0 && w.size(1) == x.size(1), "reduction shape");
  if constexpr (PackedB) {
    TORCH_CHECK(w.size(0) % 16 == 0 && w.size(0) % FEATURES == 0,
                "packed features must be a multiple of 128");
  } else {
    TORCH_CHECK(x.size(1) % K_STAGE == 0,
                "staged path currently accepts K as a multiple of 64");
  }
  const int64_t rows = x.size(0), width = w.size(0), reduction = x.size(1);
  auto y = torch::empty({rows, width}, x.options());
  matrix_kernel<PackedB><<<dim3((width + FEATURES - 1) / FEATURES), 256, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
      (const BF16*)x.data_ptr(), (const BF16*)w.data_ptr(), (BF16*)y.data_ptr(),
      rows, width, reduction);
  TORCH_CHECK(cudaPeekAtLastError() == cudaSuccess, "matrix kernel launch: ",
              cudaGetErrorString(cudaPeekAtLastError()));
  return y;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_blas", &cublas_gemm);
  m.def("matrix_staged", &run_matrix<false>);
  m.def("matrix_packed", &run_matrix<true>);
}

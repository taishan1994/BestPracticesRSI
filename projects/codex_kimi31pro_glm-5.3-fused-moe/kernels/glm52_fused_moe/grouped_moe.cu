#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>

namespace {
constexpr int E = 256, H = 4096, I = 2048;
using BF16 = __nv_bfloat16;
inline void cuda_ok(cudaError_t s) { TORCH_CHECK(s == cudaSuccess, cudaGetErrorString(s)); }
inline void blas_ok(cublasStatus_t s) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cuBLAS grouped GEMM status ", int(s)); }

// A separate planning stream is unnecessary for this control: all operations
// execute in the caller's CUDA stream and use only device-resident metadata.
__global__ __launch_bounds__(256) void count_routes(
    const int64_t* ids, int n, int* counts) {
  int e = blockIdx.x, local = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += ids[i] == e;
  __shared__ int warp_counts[8];
  for (int delta = 16; delta; delta >>= 1) local += __shfl_down_sync(~0u, local, delta);
  if ((threadIdx.x & 31) == 0) warp_counts[threadIdx.x >> 5] = local;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 0; w < blockDim.x >> 5; ++w) local += warp_counts[w];
    counts[e] = local;
  }
}
__global__ void route_offsets(const int* counts, int* offsets) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int start = 0;
    for (int e = 0; e < E; ++e) { offsets[e] = start; start += counts[e]; }
  }
}
__global__ __launch_bounds__(256) void pack_routes(
    const int64_t* ids, const BF16* x, BF16* packed_x, int* offsets,
    int* route_ids, int n) {
  int e = blockIdx.x, row = offsets[e];
  for (int base = 0; base < n; base += 32) {
    int i = base + threadIdx.x % 32;
    bool match = i < n && ids[i] == e;
    unsigned mask = __ballot_sync(~0u, match);
    for (unsigned left = mask; left;) {
      int lane = __ffs(left) - 1; left &= left - 1;
      int target;
      if ((threadIdx.x & 31) == lane) { target = row++; }
      target = __shfl_sync(~0u, target, lane);
      if (threadIdx.x < 32) {
        int route = base + lane;
        if (threadIdx.x % 32 == 0) route_ids[target] = route;
        for (int j = threadIdx.x % 32 * 8; j < H; j += 32 * 8)
          *reinterpret_cast<uint4*>(packed_x + target * H + j) =
            *reinterpret_cast<const uint4*>(x + (route / 8) * H + j);
      }
    }
  }
}

// Four output-major pointer lists per GEMM call. For row-major row output
// [N,M,K], column-major C[M,N] = A[M,K] * B[K,N]. Here B is an output
// matrix, so its pointers are per-row; A has fixed expert stride and batching
// is implemented with one singleton problem per routed row in the control.
__global__ void make_gemm_lists(const int* offsets, const int64_t* ids,
    const BF16* w1, const BF16* w2, BF16* packed_x, BF16* gu,
    BF16* hidden, BF16* down, void* const* out1, void* const* outx,
    void* const* outh, void* const* outw1,
    void** a1, void** b1, void** c1, void** d1,
    void** a2, void** b2, void** c2, void** d2, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int e = ids[i];
  a1[i] = const_cast<BF16*>(w2 + (int64_t)e * I * H);
  b1[i] = outh + i * I;
  c1[i] = outw1 + i * H;
  d1[i] = outx + i * H;
  a2[i] = const_cast<BF16*>(w1 + (int64_t)e * 2 * I * H);
  b2[i] = outx + i * H;
  c2[i] = outh + i * I;
  d2[i] = out1 + i * (2 * I);
}
void blas_group(cublasHandle_t handle, bool down, int groups, const int* sizes,
    const void* const* a, const void* const* b, void* const* c, void* const* d,
    const void* const* a_dummy, const void* const* b_dummy,
    void* const* c_dummy, void* const* d_dummy) {
  int m = down ? I : 2 * I, n = down ? H : H, k = H;
  float alpha = 1.f, beta = 0.f;
  // This wrapper is kept small to check the installed ABI with device pointer
  // arrays. All per-group operands are allocated in one contiguous GPU buffer.
  blas_ok(cublasGemmGroupedBatchedEx_64(handle, nullptr, nullptr,
    (const int64_t*)&m, (const int64_t*)&n, (const int64_t*)&k, &alpha,
    a, CUDA_R_16BF, (const int64_t*)&k, b, CUDA_R_16BF, (const int64_t*)&k,
    &beta, c, CUDA_R_16BF, (const int64_t*)&m, groups, sizes, CUBLAS_COMPUTE_32F));
}
}

torch::Tensor grouped_reference(torch::Tensor x, torch::Tensor w) {
  int rows=x.size(0), n=w.size(0), k=w.size(2), m=w.size(1);
  auto y=torch::empty({rows,m},x.options());
  auto ptrs=torch::empty({6,rows},x.options().dtype(torch::kInt64));
  std::vector<void*> host(6*rows);
  for(int i=0;i<rows;++i){
    host[i]=x[i].data_ptr(); host[rows+i]=w[i].data_ptr(); host[2*rows+i]=y[i].data_ptr();
  }
  cuda_ok(cudaMemcpyAsync(ptrs.data_ptr(),host.data(),6*rows*sizeof(void*),cudaMemcpyHostToDevice,at::cuda::getCurrentCUDAStream()));
  auto a=(const void* const*)ptrs.data_ptr();
  int64_t mm=m, nn=1, kk=k;
  blas_ok(cublasGemmGroupedBatchedEx_64(at::cuda::getCurrentCUDABlasHandle(),nullptr,nullptr,
    (const int64_t*)&mm,(const int64_t*)&nn,(const int64_t*)&kk, (const float[]){1.f},
    a+k*0,CUDA_R_16BF,(const int64_t*)&kk,a,CUDA_R_16BF,(const int64_t*)&k,
    (const float[]){0.f},nullptr,CUDA_R_16BF,(const int64_t*)&mm,rows,nullptr,CUBLAS_COMPUTE_32F));
  return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grouped_reference", &grouped_reference); }

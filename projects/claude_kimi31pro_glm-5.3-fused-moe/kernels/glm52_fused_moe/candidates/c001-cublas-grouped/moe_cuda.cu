#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <vector>

namespace {

constexpr int E = 256;
constexpr int TOP_K = 8;
constexpr int GROUPS = E + 1;
constexpr int ALIGNMENT = 256;

struct Layout {
  int64_t xg;
  int64_t gate_up;
  int64_t hidden;
  int64_t down;
  int64_t inverse;
  int64_t counts;
  int64_t offsets;
  int64_t row_ptr;
  int64_t a1;
  int64_t b1;
  int64_t c1;
  int64_t a2;
  int64_t b2;
  int64_t c2;
  int64_t total;
};

int64_t allocate(int64_t& offset, int64_t bytes) {
  offset = (offset + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
  const int64_t result = offset;
  offset += bytes;
  return result;
}

Layout make_layout(int64_t t) {
  constexpr int64_t H = 4096;
  constexpr int64_t I = 2048;
  const int64_t routed_rows = t * TOP_K;
  const int64_t rows = routed_rows + t;
  int64_t offset = 0;
  Layout layout;
  layout.xg = allocate(offset, rows * H * 2);
  layout.gate_up = allocate(offset, rows * 2 * I * 2);
  layout.hidden = allocate(offset, rows * I * 2);
  layout.down = allocate(offset, rows * H * 2);
  layout.inverse = allocate(offset, routed_rows * sizeof(int));
  layout.counts = allocate(offset, E * sizeof(int));
  layout.offsets = allocate(offset, GROUPS * sizeof(int));
  layout.row_ptr = allocate(offset, E * sizeof(int));
  layout.a1 = allocate(offset, GROUPS * sizeof(void*));
  layout.b1 = allocate(offset, GROUPS * sizeof(void*));
  layout.c1 = allocate(offset, GROUPS * sizeof(void*));
  layout.a2 = allocate(offset, GROUPS * sizeof(void*));
  layout.b2 = allocate(offset, GROUPS * sizeof(void*));
  layout.c2 = allocate(offset, GROUPS * sizeof(void*));
  layout.total = allocate(offset, 0);
  return layout;
}

template <typename T>
T* at_offset(uint8_t* base, int64_t offset) {
  return reinterpret_cast<T*>(base + offset);
}

struct Workspace {
  __nv_bfloat16* xg;
  __nv_bfloat16* gate_up;
  __nv_bfloat16* hidden;
  __nv_bfloat16* down;
  int* inverse;
  int* counts;
  int* offsets;
  int* row_ptr;
  const void** a1;
  const void** b1;
  void** c1;
  const void** a2;
  const void** b2;
  void** c2;
};

Workspace bind_workspace(const torch::Tensor& storage, const Layout& l) {
  uint8_t* base = storage.data_ptr<uint8_t>();
  return {
      at_offset<__nv_bfloat16>(base, l.xg),
      at_offset<__nv_bfloat16>(base, l.gate_up),
      at_offset<__nv_bfloat16>(base, l.hidden),
      at_offset<__nv_bfloat16>(base, l.down),
      at_offset<int>(base, l.inverse),
      at_offset<int>(base, l.counts),
      at_offset<int>(base, l.offsets),
      at_offset<int>(base, l.row_ptr),
      at_offset<const void*>(base, l.a1),
      at_offset<const void*>(base, l.b1),
      at_offset<void*>(base, l.c1),
      at_offset<const void*>(base, l.a2),
      at_offset<const void*>(base, l.b2),
      at_offset<void*>(base, l.c2),
  };
}

__global__ void count_routes(const int64_t* ids, int route_count, int* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < route_count) {
    atomicAdd(counts + static_cast<int>(ids[i]), 1);
  }
}

__global__ void prepare_metadata(
    const int* counts,
    int* offsets,
    int* row_ptr,
    int t,
    int h_size,
    int i_size,
    const __nv_bfloat16* xg,
    __nv_bfloat16* gate_up,
    __nv_bfloat16* hidden,
    __nv_bfloat16* down,
    const __nv_bfloat16* w1r,
    const __nv_bfloat16* w2r,
    const __nv_bfloat16* w1s,
    const __nv_bfloat16* w2s,
    const void** a1,
    const void** b1,
    void** c1,
    const void** a2,
    const void** b2,
    void** c2) {
  __shared__ int prefix[E];
  const int e = threadIdx.x;
  const int count = counts[e];
  prefix[e] = count;
  __syncthreads();
  for (int stride = 1; stride < E; stride <<= 1) {
    const int add = e >= stride ? prefix[e - stride] : 0;
    __syncthreads();
    prefix[e] += add;
    __syncthreads();
  }
  const int offset = prefix[e] - count;
  offsets[e] = offset;
  row_ptr[e] = offset;
  if (e == E - 1) {
    offsets[E] = prefix[e];
  }
  __syncthreads();

  const int64_t x_row = static_cast<int64_t>(offset);
  a1[e] = w1r + static_cast<int64_t>(e) * 2 * i_size * h_size;
  b1[e] = xg + x_row * h_size;
  c1[e] = gate_up + x_row * 2 * i_size;
  a2[e] = w2r + static_cast<int64_t>(e) * h_size * i_size;
  b2[e] = hidden + x_row * i_size;
  c2[e] = down + x_row * h_size;
  if (e == 0) {
    const int64_t shared_row = static_cast<int64_t>(t) * TOP_K;
    a1[E] = w1s;
    b1[E] = xg + shared_row * h_size;
    c1[E] = gate_up + shared_row * 2 * i_size;
    a2[E] = w2s;
    b2[E] = hidden + shared_row * i_size;
    c2[E] = down + shared_row * h_size;
  }
}

__global__ void gather_scatter(
    const __nv_bfloat16* x,
    const int64_t* ids,
    int t,
    int h_size,
    int* row_ptr,
    const int* offsets,
    int* inverse,
    __nv_bfloat16* xg) {
  const int route = blockIdx.x;
  const int routed_count = t * TOP_K;
  __shared__ int destination_shared;
  int token;
  int destination;
  if (route < routed_count) {
    token = route / TOP_K;
    if (threadIdx.x == 0) {
      const int lane = route % TOP_K;
      const int expert = static_cast<int>(ids[route]);
      destination_shared = atomicAdd(row_ptr + expert, 1);
      inverse[route] = destination_shared;
    }
    __syncthreads();
    destination = destination_shared;
  } else {
    token = route - routed_count;
    destination = routed_count + token;
  }

  constexpr int VECTORS_PER_ROW = 4096 / 8;
  const uint4* source = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(token) * h_size);
  uint4* target = reinterpret_cast<uint4*>(xg + static_cast<int64_t>(destination) * h_size);
  for (int i = threadIdx.x; i < VECTORS_PER_ROW; i += blockDim.x) {
    target[i] = source[i];
  }
}

__global__ void silu_multiply(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* hidden,
    int64_t rows,
    int i_size) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < rows * i_size) {
    const int64_t row = index / i_size;
    const int column = static_cast<int>(index - row * i_size);
    const float gate = __bfloat162float(gate_up[row * 2 * i_size + column]);
    const float up = __bfloat162float(gate_up[row * 2 * i_size + i_size + column]);
    const float activated = gate / (1.0f + expf(-gate)) * up;
    hidden[index] = __float2bfloat16(activated);
  }
}

__global__ void combine(
    const __nv_bfloat16* down,
    const int* inverse,
    const __nv_bfloat16* expert_weights,
    __nv_bfloat16* output,
    int t,
    int h_size) {
  __shared__ int rows[TOP_K];
  __shared__ float weights[TOP_K];
  const int token = blockIdx.x;
  if (threadIdx.x < TOP_K) {
    const int route = token * TOP_K + threadIdx.x;
    rows[threadIdx.x] = inverse[route];
    weights[threadIdx.x] = __bfloat162float(expert_weights[route]);
  }
  __syncthreads();
  const int routed_count = t * TOP_K;
  for (int column = threadIdx.x; column < h_size; column += blockDim.x) {
    float sum = __bfloat162float(
        down[(static_cast<int64_t>(routed_count) + token) * h_size + column]);
    for (int lane = 0; lane < TOP_K; ++lane) {
      const float y = __bfloat162float(
          down[static_cast<int64_t>(rows[lane]) * h_size + column]);
      sum += y * weights[lane];
    }
    output[static_cast<int64_t>(token) * h_size + column] = __float2bfloat16(sum);
  }
}

void check_cublas(cublasStatus_t status, const char* operation) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, operation, " failed: ", static_cast<int>(status));
}

void grouped_gemm(
    cublasHandle_t handle,
    const std::array<int, GROUPS>& host_rows,
    int n_dimension,
    int k_dimension,
    const void* const* weights,
    const void* const* activations,
    void** outputs) {
  std::array<cublasOperation_t, GROUPS> transa;
  std::array<cublasOperation_t, GROUPS> transb;
  std::array<int, GROUPS> m;
  std::array<int, GROUPS> k;
  std::array<int, GROUPS> lda;
  std::array<int, GROUPS> ldb;
  std::array<int, GROUPS> ldc;
  std::array<int, GROUPS> group_size;
  std::array<float, GROUPS> alpha;
  std::array<float, GROUPS> beta;
  transa.fill(CUBLAS_OP_T);
  transb.fill(CUBLAS_OP_N);
  m.fill(n_dimension);
  k.fill(k_dimension);
  lda.fill(k_dimension);
  ldb.fill(k_dimension);
  ldc.fill(n_dimension);
  group_size.fill(1);
  alpha.fill(1.0f);
  beta.fill(0.0f);
  check_cublas(
      cublasGemmGroupedBatchedEx(
          handle,
          transa.data(),
          transb.data(),
          m.data(),
          host_rows.data(),
          k.data(),
          alpha.data(),
          weights,
          CUDA_R_16BF,
          lda.data(),
          activations,
          CUDA_R_16BF,
          ldb.data(),
          beta.data(),
          outputs,
          CUDA_R_16BF,
          ldc.data(),
          GROUPS,
          group_size.data(),
          CUBLAS_COMPUTE_32F),
      "cublasGemmGroupedBatchedEx");
}

}  // namespace

int64_t workspace_bytes(int64_t t) {
  TORCH_CHECK(t > 0, "T must be positive");
  return make_layout(t).total;
}

torch::Tensor moe_forward(
    const torch::Tensor& x,
    const torch::Tensor& expert_ids,
    const torch::Tensor& expert_weights,
    const torch::Tensor& w1_routed,
    const torch::Tensor& w2_routed,
    const torch::Tensor& w1_shared,
    const torch::Tensor& w2_shared,
    const torch::Tensor& workspace_storage) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 4096);
  const int64_t t64 = x.size(0);
  TORCH_CHECK(t64 > 0 && t64 <= 1000000, "invalid T");
  const int t = static_cast<int>(t64);
  TORCH_CHECK(expert_ids.is_contiguous() && expert_ids.scalar_type() == at::kLong);
  TORCH_CHECK(expert_ids.sizes() == std::vector<int64_t>({t64, TOP_K}));
  TORCH_CHECK(expert_weights.is_contiguous() && expert_weights.scalar_type() == at::kBFloat16);
  TORCH_CHECK(expert_weights.sizes() == expert_ids.sizes());
  TORCH_CHECK(w1_routed.is_contiguous() && w1_routed.scalar_type() == at::kBFloat16);
  TORCH_CHECK(w2_routed.is_contiguous() && w2_routed.scalar_type() == at::kBFloat16);
  TORCH_CHECK(w1_shared.is_contiguous() && w1_shared.scalar_type() == at::kBFloat16);
  TORCH_CHECK(w2_shared.is_contiguous() && w2_shared.scalar_type() == at::kBFloat16);
  TORCH_CHECK(w1_routed.sizes() == std::vector<int64_t>({E, 4096, 4096}));
  TORCH_CHECK(w2_routed.sizes() == std::vector<int64_t>({E, 4096, 2048}));
  TORCH_CHECK(w1_shared.sizes() == std::vector<int64_t>({1, 4096, 4096}));
  TORCH_CHECK(w2_shared.sizes() == std::vector<int64_t>({1, 4096, 2048}));
  const Layout layout = make_layout(t64);
  TORCH_CHECK(workspace_storage.is_contiguous() && workspace_storage.scalar_type() == at::kByte);
  TORCH_CHECK(workspace_storage.numel() >= layout.total);
  Workspace workspace = bind_workspace(workspace_storage, layout);

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const __nv_bfloat16* w1r = reinterpret_cast<const __nv_bfloat16*>(w1_routed.data_ptr());
  const __nv_bfloat16* w2r = reinterpret_cast<const __nv_bfloat16*>(w2_routed.data_ptr());
  const __nv_bfloat16* w1s = reinterpret_cast<const __nv_bfloat16*>(w1_shared.data_ptr());
  const __nv_bfloat16* w2s = reinterpret_cast<const __nv_bfloat16*>(w2_shared.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(workspace.counts, 0, E * sizeof(int), stream));
  count_routes<<<(t * TOP_K + 255) / 256, 256, 0, stream>>>(
      expert_ids.data_ptr<int64_t>(), t * TOP_K, workspace.counts);

  std::array<int, GROUPS> host_rows;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      host_rows.data(), workspace.counts, E * sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  host_rows[E] = t;

  prepare_metadata<<<1, E, 0, stream>>>(
      workspace.counts,
      workspace.offsets,
      workspace.row_ptr,
      t,
      4096,
      2048,
      workspace.xg,
      workspace.gate_up,
      workspace.hidden,
      workspace.down,
      w1r,
      w2r,
      w1s,
      w2s,
      workspace.a1,
      workspace.b1,
      workspace.c1,
      workspace.a2,
      workspace.b2,
      workspace.c2);
  C10_CUDA_CHECK(cudaGetLastError());
  gather_scatter<<<t * (TOP_K + 1), 256, 0, stream>>>(
      x_ptr,
      expert_ids.data_ptr<int64_t>(),
      t,
      4096,
      workspace.row_ptr,
      workspace.offsets,
      workspace.inverse,
      workspace.xg);
  C10_CUDA_CHECK(cudaGetLastError());

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream");
  check_cublas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
  grouped_gemm(handle, host_rows, 4096, 4096, workspace.a1, workspace.b1, workspace.c1);
  const int64_t rows = t64 * (TOP_K + 1);
  silu_multiply<<<(rows * 2048 + 255) / 256, 256, 0, stream>>>(
      workspace.gate_up, workspace.hidden, rows, 2048);
  C10_CUDA_CHECK(cudaGetLastError());
  grouped_gemm(handle, host_rows, 4096, 2048, workspace.a2, workspace.b2, workspace.c2);
  torch::Tensor output = torch::empty({t64, 4096}, x.options());
  combine<<<t, 256, 0, stream>>>(
      workspace.down,
      workspace.inverse,
      reinterpret_cast<const __nv_bfloat16*>(expert_weights.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      t,
      4096);
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes, "Workspace bytes for T tokens");
  m.def("forward", &moe_forward, "C001 grouped BF16 fused MoE forward");
}

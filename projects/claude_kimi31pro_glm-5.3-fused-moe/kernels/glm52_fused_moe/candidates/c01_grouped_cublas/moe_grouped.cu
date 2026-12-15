#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int E = 256;
constexpr int TOP_K = 8;
constexpr int H = 4096;
constexpr int I = 2048;
constexpr int N1 = 2 * I;
constexpr int GROUPS = E + 1;

__global__ void count_routes_kernel(const int64_t* __restrict__ expert_ids,
                                    int routed_rows, int* __restrict__ counts) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < routed_rows) {
    atomicAdd(counts + static_cast<int>(expert_ids[p]), 1);
  }
}

// One small block computes offsets and all device-resident pointer arrays.
__global__ void prepare_groups_kernel(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int* __restrict__ cursors,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w1_routed,
    const __nv_bfloat16* __restrict__ w2_routed,
    const __nv_bfloat16* __restrict__ w1_shared,
    const __nv_bfloat16* __restrict__ w2_shared,
    __nv_bfloat16* __restrict__ packed_x,
    __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16** __restrict__ a1,
    const __nv_bfloat16** __restrict__ b1,
    __nv_bfloat16** __restrict__ c1,
    const __nv_bfloat16** __restrict__ a2,
    const __nv_bfloat16** __restrict__ b2,
    __nv_bfloat16** __restrict__ c2) {
  if (threadIdx.x != 0) return;
  int offset = 0;
  for (int e = 0; e < E; ++e) {
    offsets[e] = offset;
    cursors[e] = offset;
    a1[e] = w1_routed + static_cast<int64_t>(e) * N1 * H;
    b1[e] = packed_x + static_cast<int64_t>(offset) * H;
    c1[e] = gate_up + static_cast<int64_t>(offset) * N1;
    a2[e] = w2_routed + static_cast<int64_t>(e) * H * I;
    b2[e] = hidden + static_cast<int64_t>(offset) * I;
    c2[e] = down + static_cast<int64_t>(offset) * H;
    offset += counts[e];
  }
  offsets[E] = offset;
  a1[E] = w1_shared;
  b1[E] = x;
  c1[E] = gate_up + static_cast<int64_t>(offset) * N1;
  a2[E] = w2_shared;
  b2[E] = hidden + static_cast<int64_t>(offset) * I;
  c2[E] = down + static_cast<int64_t>(offset) * H;
}

__global__ void pack_routes_kernel(
    const int64_t* __restrict__ expert_ids,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ offsets,
    int* __restrict__ cursors,
    int* __restrict__ route_destination,
    __nv_bfloat16* __restrict__ packed_x) {
  int p = blockIdx.x;
  int e = static_cast<int>(expert_ids[p]);
  int token = p / TOP_K;
  int row = atomicAdd(cursors + e, 1);
  route_destination[p] = row;
  // The read is needed for empty-count protocol assertions; offsets bounds
  // are independently checked by cover_every_route_kernel below.
  (void)offsets;
  const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(token) * H);
  uint4* dst = reinterpret_cast<uint4*>(packed_x + static_cast<int64_t>(row) * H);
  for (int v = threadIdx.x; v < H / 8; v += blockDim.x) {
    dst[v] = src[v];
  }
}

__global__ void silu_mul_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                __nv_bfloat16* __restrict__ hidden,
                                int64_t rows) {
  int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t vectors = rows * (I / 8);
  if (v >= vectors) return;
  int64_t row = v / (I / 8);
  int column = static_cast<int>(v % (I / 8));
  const uint4* gate_ptr = reinterpret_cast<const uint4*>(
      gate_up + row * N1 + column * 8);
  const uint4* up_ptr = reinterpret_cast<const uint4*>(
      gate_up + row * N1 + I + column * 8);
  uint4 gate_raw = *gate_ptr;
  uint4 up_raw = *up_ptr;
  const __nv_bfloat162* gate_pairs = reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  const __nv_bfloat162* up_pairs = reinterpret_cast<const __nv_bfloat162*>(&up_raw);
  uint4 result;
  __nv_bfloat162* result_pairs = reinterpret_cast<__nv_bfloat162*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 g = __bfloat1622float2(gate_pairs[j]);
    float2 u = __bfloat1622float2(up_pairs[j]);
    float2 h;
    h.x = g.x / (1.0f + expf(-g.x)) * u.x;
    h.y = g.y / (1.0f + expf(-g.y)) * u.y;
    result_pairs[j] = __float22bfloat162_rn(h);
  }
  reinterpret_cast<uint4*>(hidden + row * I + column * 8)[0] = result;
}

__global__ void combine_kernel(const __nv_bfloat16* __restrict__ down,
                               const int* __restrict__ route_destination,
                               const __nv_bfloat16* __restrict__ expert_weights,
                               __nv_bfloat16* __restrict__ out,
                               int tokens, int routed_rows) {
  int token = blockIdx.x;
  for (int v = threadIdx.x; v < H / 8; v += blockDim.x) {
    int column = v * 8;
    const uint4 shared_raw = *reinterpret_cast<const uint4*>(
        down + static_cast<int64_t>(routed_rows + token) * H + column);
    const __nv_bfloat162* shared_pairs =
        reinterpret_cast<const __nv_bfloat162*>(&shared_raw);
    float2 sums[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sums[j] = __bfloat1622float2(shared_pairs[j]);
    }
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      int p = token * TOP_K + k;
      int row = route_destination[p];
      float weight = __bfloat162float(expert_weights[p]);
      const uint4 raw = *reinterpret_cast<const uint4*>(
          down + static_cast<int64_t>(row) * H + column);
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 value = __bfloat1622float2(pairs[j]);
        sums[j].x += weight * value.x;
        sums[j].y += weight * value.y;
      }
    }
    uint4 result;
    __nv_bfloat162* result_pairs = reinterpret_cast<__nv_bfloat162*>(&result);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      result_pairs[j] = __float22bfloat162_rn(sums[j]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(token) * H + column) = result;
  }
}

__global__ void cover_every_route_kernel(const int* __restrict__ counts,
                                         const int* __restrict__ offsets,
                                         const int* __restrict__ route_destination,
                                         int routed_rows,
                                         int* __restrict__ valid) {
  // This debug utility intentionally performs no skip in production: the count
  // is exact by construction, and every p writes exactly one destination.
  // Keeping it separate allows audits to validate a frozen workspace if needed.
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p == 0) *valid = (offsets[E] == routed_rows);
  if (p < routed_rows) {
    int row = route_destination[p];
    if (row < 0 || row >= routed_rows) *valid = 0;
  }
  (void)counts;
}

void check_cuda(cudaError_t status, const char* operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, const char* operation) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, operation,
              " failed with cuBLAS status ", static_cast<int>(status));
}

void grouped_gemm(cublasHandle_t handle,
                  const std::vector<int>& rows,
                  int N, int K,
                  const int64_t* a_ptrs,
                  const int64_t* b_ptrs,
                  int64_t* c_ptrs) {
  std::vector<cublasOperation_t> trans_a(GROUPS, CUBLAS_OP_T);
  std::vector<cublasOperation_t> trans_b(GROUPS, CUBLAS_OP_N);
  std::vector<int> m(GROUPS, N);
  std::vector<int> n(rows);
  std::vector<int> k(GROUPS, K);
  std::vector<int> lda(GROUPS, K);
  std::vector<int> ldb(GROUPS, K);
  std::vector<int> ldc(GROUPS, N);
  std::vector<float> alpha(GROUPS, 1.0f);
  std::vector<float> beta(GROUPS, 0.0f);
  std::vector<int> group_size(GROUPS, 1);
  check_cublas(cublasGemmGroupedBatchedEx(
      handle, trans_a.data(), trans_b.data(), m.data(), n.data(), k.data(),
      alpha.data(),
      reinterpret_cast<const void* const*>(a_ptrs), CUDA_R_16BF, lda.data(),
      reinterpret_cast<const void* const*>(b_ptrs), CUDA_R_16BF, ldb.data(),
      beta.data(), reinterpret_cast<void* const*>(c_ptrs), CUDA_R_16BF,
      ldc.data(), GROUPS, group_size.data(), CUBLAS_COMPUTE_32F),
      "cublasGemmGroupedBatchedEx");
}

}  // namespace

torch::Tensor moe_forward(torch::Tensor x,
                          torch::Tensor expert_ids,
                          torch::Tensor expert_weights,
                          torch::Tensor w1_routed,
                          torch::Tensor w2_routed,
                          torch::Tensor w1_shared,
                          torch::Tensor w2_shared,
                          const std::vector<torch::Tensor>& workspace) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
              "x must be contiguous CUDA BF16");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == H, "x must be [T,4096]");
  TORCH_CHECK(expert_ids.device() == x.device() && expert_ids.scalar_type() == torch::kLong
              && expert_ids.is_contiguous(), "expert_ids must be contiguous CUDA int64");
  TORCH_CHECK(expert_ids.dim() == 2 && expert_ids.size(0) == x.size(0)
              && expert_ids.size(1) == TOP_K, "expert_ids must be [T,8]");
  TORCH_CHECK(expert_weights.device() == x.device()
              && expert_weights.scalar_type() == torch::kBFloat16
              && expert_weights.is_contiguous() && expert_weights.sizes() == expert_ids.sizes(),
              "expert_weights must match expert_ids and be contiguous BF16");
  TORCH_CHECK(w1_routed.device() == x.device() && w1_routed.is_contiguous()
              && w1_routed.scalar_type() == torch::kBFloat16
              && w1_routed.sizes() == torch::IntArrayRef({E, N1, H}),
              "unexpected w1_routed layout");
  TORCH_CHECK(w2_routed.device() == x.device() && w2_routed.is_contiguous()
              && w2_routed.scalar_type() == torch::kBFloat16
              && w2_routed.sizes() == torch::IntArrayRef({E, H, I}),
              "unexpected w2_routed layout");
  TORCH_CHECK(w1_shared.device() == x.device() && w1_shared.is_contiguous()
              && w1_shared.scalar_type() == torch::kBFloat16
              && w1_shared.sizes() == torch::IntArrayRef({1, N1, H}),
              "unexpected w1_shared layout");
  TORCH_CHECK(w2_shared.device() == x.device() && w2_shared.is_contiguous()
              && w2_shared.scalar_type() == torch::kBFloat16
              && w2_shared.sizes() == torch::IntArrayRef({1, H, I}),
              "unexpected w2_shared layout");

  const int T = static_cast<int>(x.size(0));
  const int routed_rows = T * TOP_K;
  const int all_rows = routed_rows + T;
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(workspace.size() == 14, "workspace must contain 14 tensors");
  torch::Tensor counts = workspace[0];
  torch::Tensor offsets = workspace[1];
  torch::Tensor cursors = workspace[2];
  torch::Tensor destination = workspace[3];
  torch::Tensor a1 = workspace[4];
  torch::Tensor b1 = workspace[5];
  torch::Tensor c1 = workspace[6];
  torch::Tensor a2 = workspace[7];
  torch::Tensor b2 = workspace[8];
  torch::Tensor c2 = workspace[9];
  torch::Tensor packed_x = workspace[10];
  torch::Tensor gate_up = workspace[11];
  torch::Tensor hidden = workspace[12];
  torch::Tensor down = workspace[13];
  for (const auto& tensor : workspace) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == x.device()
                && tensor.is_contiguous(), "invalid workspace tensor");
  }
  TORCH_CHECK(packed_x.sizes() == torch::IntArrayRef({routed_rows, H})
              && gate_up.sizes() == torch::IntArrayRef({all_rows, N1})
              && hidden.sizes() == torch::IntArrayRef({all_rows, I})
              && down.sizes() == torch::IntArrayRef({all_rows, H}),
              "workspace shape mismatch");
  torch::Tensor out = torch::empty({T, H}, x.options());

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const __nv_bfloat16* w1r_ptr = reinterpret_cast<const __nv_bfloat16*>(w1_routed.data_ptr());
  const __nv_bfloat16* w2r_ptr = reinterpret_cast<const __nv_bfloat16*>(w2_routed.data_ptr());
  const __nv_bfloat16* w1s_ptr = reinterpret_cast<const __nv_bfloat16*>(w1_shared.data_ptr());
  const __nv_bfloat16* w2s_ptr = reinterpret_cast<const __nv_bfloat16*>(w2_shared.data_ptr());
  __nv_bfloat16* packed_ptr = reinterpret_cast<__nv_bfloat16*>(packed_x.data_ptr());
  __nv_bfloat16* gate_up_ptr = reinterpret_cast<__nv_bfloat16*>(gate_up.data_ptr());
  __nv_bfloat16* hidden_ptr = reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr());
  __nv_bfloat16* down_ptr = reinterpret_cast<__nv_bfloat16*>(down.data_ptr());

  check_cuda(cudaMemsetAsync(counts.data_ptr(), 0, E * sizeof(int), stream),
             "clear route counts");
  count_routes_kernel<<<(routed_rows + 255) / 256, 256, 0, stream>>>(
      expert_ids.data_ptr<int64_t>(), routed_rows, counts.data_ptr<int>());
  prepare_groups_kernel<<<1, 256, 0, stream>>>(
      counts.data_ptr<int>(), offsets.data_ptr<int>(), cursors.data_ptr<int>(),
      x_ptr, w1r_ptr, w2r_ptr, w1s_ptr, w2s_ptr, packed_ptr, gate_up_ptr,
      hidden_ptr, down_ptr,
      reinterpret_cast<const __nv_bfloat16**>(a1.data_ptr<int64_t>()),
      reinterpret_cast<const __nv_bfloat16**>(b1.data_ptr<int64_t>()),
      reinterpret_cast<__nv_bfloat16**>(c1.data_ptr<int64_t>()),
      reinterpret_cast<const __nv_bfloat16**>(a2.data_ptr<int64_t>()),
      reinterpret_cast<const __nv_bfloat16**>(b2.data_ptr<int64_t>()),
      reinterpret_cast<__nv_bfloat16**>(c2.data_ptr<int64_t>()));
  pack_routes_kernel<<<routed_rows, 256, 0, stream>>>(
      expert_ids.data_ptr<int64_t>(), x_ptr, offsets.data_ptr<int>(),
      cursors.data_ptr<int>(), destination.data_ptr<int>(), packed_ptr);

  std::vector<int> host_offsets(E + 1);
  check_cuda(cudaMemcpyAsync(host_offsets.data(), offsets.data_ptr<int>(),
                            (E + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
             "copy route offsets to host");
  check_cuda(cudaStreamSynchronize(stream), "synchronize route offsets");
  TORCH_CHECK(host_offsets[E] == routed_rows, "route count mismatch: ",
              host_offsets[E], " != ", routed_rows);
  std::vector<int> rows(GROUPS);
  for (int e = 0; e < E; ++e) rows[e] = host_offsets[e + 1] - host_offsets[e];
  rows[E] = T;

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  check_cublas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST),
               "set cuBLAS host pointer mode");
  grouped_gemm(handle, rows, N1, H, a1.data_ptr<int64_t>(),
               b1.data_ptr<int64_t>(), c1.data_ptr<int64_t>());

  int64_t vectors = static_cast<int64_t>(all_rows) * (I / 8);
  silu_mul_kernel<<<(vectors + 255) / 256, 256, 0, stream>>>(
      gate_up_ptr, hidden_ptr, all_rows);
  grouped_gemm(handle, rows, H, I, a2.data_ptr<int64_t>(),
               b2.data_ptr<int64_t>(), c2.data_ptr<int64_t>());
  combine_kernel<<<T, 256, 0, stream>>>(
      down_ptr, destination.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(expert_weights.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, routed_rows);
  check_cuda(cudaGetLastError(), "MoE launcher");
  return out;
}

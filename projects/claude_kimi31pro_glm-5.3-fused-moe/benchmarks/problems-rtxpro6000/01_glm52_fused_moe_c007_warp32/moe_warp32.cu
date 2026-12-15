#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"

namespace {

constexpr int E = 256;
constexpr int TOP_K = 8;
constexpr int CAPACITY = E + 1;
constexpr int ALIGNMENT = 256;

using BF16 = __nv_bfloat16;
using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
    cutlass::ComplexTransform::kNone, 8,
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
    cutlass::ComplexTransform::kNone, 8,
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<cutlass::bfloat16_t, 8, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    4, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using GroupedGemm = cutlass::gemm::device::GemmGrouped<GemmKernel>;

struct Layout {
  int64_t xg, gate_up, hidden, down;
  int64_t inverse, counts, offsets, row_ptr;
  int64_t problems, lda, ldb, ldc, ldd;
  int64_t a, b, c, d;
  int64_t total;
};

int64_t allocate(int64_t& offset, int64_t bytes) {
  offset = (offset + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
  const int64_t result = offset;
  offset += bytes;
  return result;
}

Layout make_layout(int64_t t) {
  const int64_t routed_rows = t * TOP_K;
  const int64_t rows = routed_rows + t;
  int64_t offset = 0;
  Layout layout;
  layout.xg = allocate(offset, rows * 4096 * 2);
  layout.gate_up = allocate(offset, rows * 4096 * 2);
  layout.hidden = allocate(offset, rows * 2048 * 2);
  layout.down = allocate(offset, rows * 4096 * 2);
  layout.inverse = allocate(offset, routed_rows * sizeof(int));
  layout.counts = allocate(offset, E * sizeof(int));
  layout.offsets = allocate(offset, CAPACITY * sizeof(int));
  layout.row_ptr = allocate(offset, E * sizeof(int));
  layout.problems = allocate(offset, CAPACITY * sizeof(cutlass::gemm::GemmCoord));
  layout.lda = allocate(offset, CAPACITY * sizeof(int64_t));
  layout.ldb = allocate(offset, CAPACITY * sizeof(int64_t));
  layout.ldc = allocate(offset, CAPACITY * sizeof(int64_t));
  layout.ldd = allocate(offset, CAPACITY * sizeof(int64_t));
  layout.a = allocate(offset, CAPACITY * sizeof(BF16*));
  layout.b = allocate(offset, CAPACITY * sizeof(BF16*));
  layout.c = allocate(offset, CAPACITY * sizeof(BF16*));
  layout.d = allocate(offset, CAPACITY * sizeof(BF16*));
  layout.total = allocate(offset, 0);
  return layout;
}

template <typename T>
T* at_offset(uint8_t* base, int64_t offset) {
  return reinterpret_cast<T*>(base + offset);
}

struct Workspace {
  BF16 *xg, *gate_up, *hidden, *down;
  int *inverse, *counts, *offsets, *row_ptr;
  cutlass::gemm::GemmCoord* problems;
  int64_t *lda, *ldb, *ldc, *ldd;
  BF16 **a, **b, **c, **d;
};

Workspace bind(const torch::Tensor& storage, const Layout& layout) {
  uint8_t* base = storage.data_ptr<uint8_t>();
  return {
      at_offset<BF16>(base, layout.xg),
      at_offset<BF16>(base, layout.gate_up),
      at_offset<BF16>(base, layout.hidden),
      at_offset<BF16>(base, layout.down),
      at_offset<int>(base, layout.inverse),
      at_offset<int>(base, layout.counts),
      at_offset<int>(base, layout.offsets),
      at_offset<int>(base, layout.row_ptr),
      at_offset<cutlass::gemm::GemmCoord>(base, layout.problems),
      at_offset<int64_t>(base, layout.lda),
      at_offset<int64_t>(base, layout.ldb),
      at_offset<int64_t>(base, layout.ldc),
      at_offset<int64_t>(base, layout.ldd),
      at_offset<BF16*>(base, layout.a),
      at_offset<BF16*>(base, layout.b),
      at_offset<BF16*>(base, layout.c),
      at_offset<BF16*>(base, layout.d),
  };
}

__global__ void count_routes(const int64_t* ids, int route_count, int* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < route_count) {
    atomicAdd(counts + static_cast<int>(ids[i]), 1);
  }
}

__global__ void prepare_metadata(const int* counts, int* offsets, int* row_ptr) {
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
  if (e == E - 1) offsets[E] = prefix[e];
}

__global__ void gather_scatter(
    const BF16* x, const int64_t* ids, int t, int* row_ptr,
    int* inverse, BF16* xg) {
  const int route = blockIdx.x;
  const int routed_count = t * TOP_K;
  __shared__ int destination_shared;
  int token, destination;
  if (route < routed_count) {
    token = route / TOP_K;
    if (threadIdx.x == 0) {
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
  const uint4* source = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(token) * 4096);
  uint4* target = reinterpret_cast<uint4*>(xg + static_cast<int64_t>(destination) * 4096);
  for (int i = threadIdx.x; i < 512; i += blockDim.x) target[i] = source[i];
}

__global__ void silu_multiply(const BF16* gate_up, BF16* hidden, int64_t elements) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    const int64_t row = index / 2048;
    const int column = static_cast<int>(index - row * 2048);
    const float gate = __bfloat162float(gate_up[row * 4096 + column]);
    const float up = __bfloat162float(gate_up[row * 4096 + 2048 + column]);
    hidden[index] = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
  }
}

__global__ void combine(
    const BF16* down, const int* inverse, const BF16* expert_weights,
    BF16* output, int t) {
  __shared__ int rows[TOP_K];
  __shared__ float weights[TOP_K];
  const int token = blockIdx.x;
  if (threadIdx.x < TOP_K) {
    const int route = token * TOP_K + threadIdx.x;
    rows[threadIdx.x] = inverse[route];
    weights[threadIdx.x] = __bfloat162float(expert_weights[route]);
  }
  __syncthreads();
  for (int column = threadIdx.x; column < 4096; column += blockDim.x) {
    float sum = __bfloat162float(down[(static_cast<int64_t>(t) * TOP_K + token) * 4096 + column]);
    for (int lane = 0; lane < TOP_K; ++lane) {
      const float y = __bfloat162float(down[static_cast<int64_t>(rows[lane]) * 4096 + column]);
      sum += y * weights[lane];
    }
    output[static_cast<int64_t>(token) * 4096 + column] = __float2bfloat16(sum);
  }
}

template <typename T, size_t N>
void upload(cudaStream_t stream, T* destination, const std::array<T, N>& source, int count) {
  C10_CUDA_CHECK(cudaMemcpyAsync(destination, source.data(), count * sizeof(T),
                                cudaMemcpyHostToDevice, stream));
}

void check_cutlass(cutlass::Status status, const char* operation) {
  TORCH_CHECK(status == cutlass::Status::kSuccess, operation, " failed with status ",
              static_cast<int>(status));
}

void grouped_gemm(
    const Workspace& workspace,
    const std::array<cutlass::gemm::GemmCoord, CAPACITY>& problems,
    int count, cudaStream_t stream) {
  auto blocks = GroupedGemm::sufficient(problems.data(), count);
  TORCH_CHECK(blocks > 0, "CUTLASS grouped GEMM has no available threadblocks");
  static_assert(sizeof(cutlass::bfloat16_t) == sizeof(BF16));
  auto* a = reinterpret_cast<cutlass::bfloat16_t**>(workspace.a);
  auto* b = reinterpret_cast<cutlass::bfloat16_t**>(workspace.b);
  auto* c = reinterpret_cast<cutlass::bfloat16_t**>(workspace.c);
  auto* d = reinterpret_cast<cutlass::bfloat16_t**>(workspace.d);
  typename GroupedGemm::Arguments arguments(
      workspace.problems, count, blocks,
      typename GroupedGemm::EpilogueOutputOp::Params(1.0f, 0.0f),
      a, b, c, d,
      workspace.lda, workspace.ldb, workspace.ldc, workspace.ldd,
      const_cast<cutlass::gemm::GemmCoord*>(problems.data()));
  TORCH_CHECK(GroupedGemm::get_workspace_size(arguments) == 0,
              "Device-only grouped scheduling should not allocate a CUTLASS workspace");
  GroupedGemm gemm;
  check_cutlass(gemm.initialize(arguments, nullptr, stream), "CUTLASS initialize");
  check_cutlass(gemm.run(stream), "CUTLASS grouped GEMM");
}

}  // namespace

int64_t workspace_bytes(int64_t t) {
  TORCH_CHECK(t > 0, "T must be positive");
  return make_layout(t).total;
}

std::vector<torch::Tensor> pack_weights(
    const torch::Tensor& w1_routed, const torch::Tensor& w2_routed,
    const torch::Tensor& w1_shared, const torch::Tensor& w2_shared) {
  const c10::cuda::CUDAGuard guard(w1_routed.device());
  for (const auto& weight : {w1_routed, w2_routed, w1_shared, w2_shared}) {
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() &&
                    weight.scalar_type() == at::kBFloat16 && weight.dim() == 3);
  }
  TORCH_CHECK(w1_routed.sizes() == std::vector<int64_t>({E, 4096, 4096}));
  TORCH_CHECK(w2_routed.sizes() == std::vector<int64_t>({E, 4096, 2048}));
  TORCH_CHECK(w1_shared.sizes() == std::vector<int64_t>({1, 4096, 4096}));
  TORCH_CHECK(w2_shared.sizes() == std::vector<int64_t>({1, 4096, 2048}));
  // Each packed expert is raw [K,M]. It is logical A=[M,K] ColumnMajor below.
  return {w1_routed.transpose(1, 2).contiguous(),
          w2_routed.transpose(1, 2).contiguous(),
          w1_shared.transpose(1, 2).contiguous(),
          w2_shared.transpose(1, 2).contiguous()};
}

torch::Tensor moe_forward(
    const torch::Tensor& x, const torch::Tensor& expert_ids,
    const torch::Tensor& expert_weights,
    const torch::Tensor& w1_packed, const torch::Tensor& w2_packed,
    const torch::Tensor& w1_shared_packed, const torch::Tensor& w2_shared_packed,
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
  for (const auto& weight : {w1_packed, w2_packed, w1_shared_packed, w2_shared_packed}) {
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.scalar_type() == at::kBFloat16);
  }
  TORCH_CHECK(w1_packed.sizes() == std::vector<int64_t>({E, 4096, 4096}));
  TORCH_CHECK(w2_packed.sizes() == std::vector<int64_t>({E, 2048, 4096}));
  TORCH_CHECK(w1_shared_packed.sizes() == std::vector<int64_t>({1, 4096, 4096}));
  TORCH_CHECK(w2_shared_packed.sizes() == std::vector<int64_t>({1, 2048, 4096}));
  const Layout layout = make_layout(t64);
  TORCH_CHECK(workspace_storage.is_contiguous() && workspace_storage.scalar_type() == at::kByte);
  TORCH_CHECK(workspace_storage.numel() >= layout.total);
  Workspace workspace = bind(workspace_storage, layout);
  const BF16* w1r = reinterpret_cast<const BF16*>(w1_packed.data_ptr());
  const BF16* w2r = reinterpret_cast<const BF16*>(w2_packed.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(workspace.counts, 0, E * sizeof(int), stream));
  count_routes<<<(t * TOP_K + 255) / 256, 256, 0, stream>>>(
      expert_ids.data_ptr<int64_t>(), t * TOP_K, workspace.counts);

  std::array<int, E> host_counts;
  C10_CUDA_CHECK(cudaMemcpyAsync(host_counts.data(), workspace.counts, E * sizeof(int),
                                cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  prepare_metadata<<<1, E, 0, stream>>>(workspace.counts, workspace.offsets, workspace.row_ptr);
  gather_scatter<<<t * (TOP_K + 1), 256, 0, stream>>>(
      reinterpret_cast<const BF16*>(x.data_ptr()), expert_ids.data_ptr<int64_t>(), t,
      workspace.row_ptr, workspace.inverse, workspace.xg);

  std::array<cutlass::gemm::GemmCoord, CAPACITY> host_problems;
  std::array<BF16*, CAPACITY> host_a, host_b, host_c, host_d;
  std::array<int64_t, CAPACITY> host_lda, host_ldb, host_ldc, host_ldd;
  int count = 0, offset = 0;
  auto add_group = [&](int m, int a_columns, int k, const BF16* a, const BF16* b,
                       BF16* c) {
    host_problems[count] = cutlass::gemm::GemmCoord(m, a_columns, k);
    host_a[count] = const_cast<BF16*>(a);
    host_b[count] = const_cast<BF16*>(b);
    host_c[count] = c;
    host_d[count] = c;
    host_lda[count] = m;
    host_ldb[count] = k;
    host_ldb[count] = k;
    host_ldc[count] = m;
    host_ldd[count] = m;
    ++count;
  };
  auto make_groups = [&](bool second) {
    count = 0;
    offset = 0;
    for (int e = 0; e < E; ++e) {
      const int m = host_counts[e];
      if (m != 0) {
        const BF16* weights = second ? w2r + static_cast<int64_t>(e) * 4096 * 2048
                                     : w1r + static_cast<int64_t>(e) * 4096 * 4096;
        const BF16* input = (second ? workspace.hidden : workspace.xg) + static_cast<int64_t>(offset) * (second ? 2048 : 4096);
        BF16* output = (second ? workspace.down : workspace.gate_up) + static_cast<int64_t>(offset) * 4096;
        add_group(4096, m, second ? 2048 : 4096, weights, input, output);
      }
      offset += m;
    }
    const int64_t shared_row = t64 * TOP_K;
    const BF16* shared_weights = second
        ? reinterpret_cast<const BF16*>(w2_shared_packed.data_ptr())
        : reinterpret_cast<const BF16*>(w1_shared_packed.data_ptr());
    add_group(4096, t, second ? 2048 : 4096, shared_weights,
              (second ? workspace.hidden : workspace.xg) + shared_row * (second ? 2048 : 4096),
              (second ? workspace.down : workspace.gate_up) + shared_row * 4096);
  };
  auto upload_groups = [&]() {
    upload(stream, workspace.problems, host_problems, count);
    upload(stream, workspace.a, host_a, count);
    upload(stream, workspace.b, host_b, count);
    upload(stream, workspace.c, host_c, count);
    upload(stream, workspace.d, host_d, count);
    upload(stream, workspace.lda, host_lda, count);
    upload(stream, workspace.ldb, host_ldb, count);
    upload(stream, workspace.ldc, host_ldc, count);
    upload(stream, workspace.ldd, host_ldd, count);
  };

  make_groups(false);
  upload_groups();
  const int64_t rows = t64 * (TOP_K + 1);
  grouped_gemm(workspace, host_problems, count, stream);
  silu_multiply<<<(rows * 2048 + 255) / 256, 256, 0, stream>>>(
      workspace.gate_up, workspace.hidden, rows * 2048);
  make_groups(true);
  upload_groups();
  grouped_gemm(workspace, host_problems, count, stream);
  torch::Tensor output = torch::empty({t64, 4096}, x.options());
  combine<<<t, 256, 0, stream>>>(
      workspace.down, workspace.inverse,
      reinterpret_cast<const BF16*>(expert_weights.data_ptr()),
      reinterpret_cast<BF16*>(output.data_ptr()), t);
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes, "Workspace bytes for T tokens");
  m.def("pack_weights", &pack_weights, "Pack [M,K] parameters to persistent [K,M] tensors");
  m.def("forward", &moe_forward, "C007 32x64 warp-shape CUTLASS grouped BF16 fused MoE forward");
}

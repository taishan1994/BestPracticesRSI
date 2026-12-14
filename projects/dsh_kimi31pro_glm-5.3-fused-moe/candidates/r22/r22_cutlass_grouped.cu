// R10: real CUTLASS C++ 2.x device grouped GEMM, plus R7 numeric helpers.
// This is deliberately not the CUTLASS Python/CuTe DSL. DeviceGrouped accepts
// a separate GemmCoord and independent pointers/strides for every expert.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstring>
#include <cstdint>

#include <cutlass/numeric_types.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

constexpr int HDIM = 4096;
constexpr int IDIM = 2048;
constexpr int THREADS = 128;

using Element = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Swizzle = cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;
using GroupMode = cutlass::gemm::kernel::GroupScheduleMode;

// A is [M,K] row-major and B is [K,N] column-major. The latter is exactly
// the low-T path passes original [N,K] row-major w1_routed/w2_routed.
// This storage is also [K,N] ColumnMajor: same values, no table transpose.
// Explicit different N,K for the two instantiations avoid cross-call reuse.
template<int TGEMM>
struct Grouped {
  using TB = cutlass::gemm::GemmShape<32, 128, 32>;
  using Warp = cutlass::gemm::GemmShape<16, 64, 32>;
  using MMA = cutlass::gemm::GemmShape<16, 8, 16>;
  static constexpr int kBPE = cutlass::sizeof_bits<Element>::value;
  using Accumulate = cutlass::epilogue::thread::LinearCombination<
      Element, 128 / kBPE, float, float>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
      Element, Row, cutlass::ComplexTransform::kNone, 8,
      Element, Column, cutlass::ComplexTransform::kNone, 8,
      Element, Row, float, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80, TB, Warp, MMA, Accumulate, Swizzle,
      5, GroupMode::kDeviceOnly>::GemmKernel;
  using Op = cutlass::gemm::device::GemmGrouped<Kernel>;
};

__global__ void swiglu_bf16(const __nv_bfloat16* v, __nv_bfloat16* y,
    int64_t n, int I) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t row = i / I;
  int col = i % I;
  float g = __bfloat162float(v[row * 2 * I + col]);
  float u = __bfloat162float(v[row * 2 * I + col + I]);
  y[i] = __float2bfloat16(g * u / (1.0f + expf(-g)));
}

__global__ void scatter_weighted_k(const __nv_bfloat16* down,
    const int64_t* source_flat, const __nv_bfloat16* route_weight,
    const bool* valid, float* out, int64_t n, int H, int K) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || !valid[i / H]) return;
  int h = i % H;
  int64_t source = source_flat[i / H];
  atomicAdd(out + (source / K) * H + h,
      __bfloat162float(down[i]) * __bfloat162float(route_weight[source]));
}

// Unchanged R7 exact-token path. It does not go through the low-T group path.
__device__ inline float block_sum(float v) {
  __shared__ float p[THREADS / 32];
  __shared__ float total;
  for (int shift = 16; shift; shift >>= 1)
    v += __shfl_down_sync(0xffffffff, v, shift);
  if ((threadIdx.x & 31) == 0) p[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    total = 0.f;
    for (int i = 0; i < THREADS / 32; ++i) total += p[i];
  }
  __syncthreads();
  return total;
}

__global__ void __launch_bounds__(THREADS) small_gate_up(
    const __nv_bfloat16* x, const __nv_bfloat16* w1,
    const __nv_bfloat16* w1_shared, const int64_t* ids,
    __nv_bfloat16* hidden, int T, int K) {
  __shared__ float xv[HDIM];
  int token = blockIdx.x / ((K + 1) * IDIM);
  int item = blockIdx.x % ((K + 1) * IDIM);
  int role = item / IDIM;
  int column = item % IDIM;
  for (int i = threadIdx.x; i < HDIM; i += THREADS)
    xv[i] = __bfloat162float(x[token * HDIM + i]);
  int expert = role == K ? -1 : (int)ids[token * K + role];
  const __nv_bfloat16* base = role == K ? w1_shared : w1 + (int64_t)expert * 2 * IDIM * HDIM;
  const __nv_bfloat16* gate_w = base + (int64_t)column * HDIM;
  const __nv_bfloat16* up_w = gate_w + (int64_t)IDIM * HDIM;
  __syncthreads();
  float gate = 0.f, up = 0.f;
  #pragma unroll 4
  for (int i = threadIdx.x; i < HDIM; i += THREADS) {
    gate = fmaf(xv[i], __bfloat162float(gate_w[i]), gate);
    up = fmaf(xv[i], __bfloat162float(up_w[i]), up);
  }
  gate = block_sum(gate);
  up = block_sum(up);
  if (threadIdx.x == 0)
    hidden[(token * (K + 1) + role) * IDIM + column] =
        __float2bfloat16(gate * up / (1.f + expf(-gate)));
}

__global__ void __launch_bounds__(THREADS) small_weighted_down(
    const __nv_bfloat16* hidden, const __nv_bfloat16* w2,
    const __nv_bfloat16* w2_shared, const int64_t* ids,
    const __nv_bfloat16* weights, __nv_bfloat16* out, int T, int K) {
  const int token = blockIdx.x / HDIM;
  const int h = blockIdx.x % HDIM;
  __shared__ float role_sum[9];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int role = warp; role <= K; role += THREADS / 32) {
    const __nv_bfloat16* wp = (role == K ? w2_shared
        : w2 + (int64_t)ids[token * K + role] * HDIM * IDIM) + h * IDIM;
    const __nv_bfloat16* hp = hidden + (token * (K + 1) + role) * IDIM;
    float partial = 0.f;
    for (int j = lane; j < IDIM; j += 32)
      partial = fmaf(__bfloat162float(hp[j]), __bfloat162float(wp[j]), partial);
    for (int shift = 16; shift; shift >>= 1)
      partial += __shfl_down_sync(0xffffffff, partial, shift);
    if (lane == 0) role_sum[role] = partial;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float acc = 0.f;
    for (int role = 0; role <= K; ++role) {
      float weight = role == K ? 1.f : __bfloat162float(weights[token * K + role]);
      acc = fmaf(role_sum[role], weight, acc);
    }
    out[token * HDIM + h] = __float2bfloat16(acc);
  }
}

namespace {

template<int TGEMM>
void run_one(torch::Tensor& packed, torch::Tensor& weights,
    const std::vector<int32_t>& counts, const std::vector<int64_t>& experts,
    const std::vector<int32_t>& row_offsets, int N, int K, torch::Tensor& out) {
  using G = typename Grouped<TGEMM>::Op;
  const int groups = static_cast<int>(counts.size());
  const int ld_b = weights.size(2);
  const int64_t batch_stride = weights.size(1) * ld_b;
  auto ip = const_cast<Element*>(reinterpret_cast<Element*>(packed.data_ptr()));
  auto wp = const_cast<Element*>(reinterpret_cast<Element*>(weights.data_ptr()));
  auto op = reinterpret_cast<Element*>(out.data_ptr());
  std::vector<cutlass::gemm::GemmCoord> coords(groups);
  std::vector<const Element*> a_ptr(groups), b_ptr(groups), c_ptr(groups);
  std::vector<Element*> d_ptr(groups);
  std::vector<int64_t> ld_a(groups, K), ld_bv(groups, ld_b), ld_c(groups, N), ld_d(groups, N);
  for (int e = 0; e < groups; ++e) {
    coords[e] = cutlass::gemm::GemmCoord(counts[e], N, K);
    a_ptr[e] = ip + static_cast<int64_t>(row_offsets[e]) * K;
    b_ptr[e] = wp + static_cast<int64_t>(experts[e]) * batch_stride;
    c_ptr[e] = op;
    d_ptr[e] = op + static_cast<int64_t>(row_offsets[e]) * N;
  }
  const std::size_t coord_bytes =
      static_cast<std::size_t>(groups) * sizeof(cutlass::gemm::GemmCoord);
  const std::size_t pointer_bytes = static_cast<std::size_t>(groups) * sizeof(Element*);
  const std::size_t stride_bytes = static_cast<std::size_t>(groups) * sizeof(int64_t);
  const std::size_t a_byte = coord_bytes;
  const std::size_t b_byte = a_byte + pointer_bytes;
  const std::size_t c_byte = b_byte + pointer_bytes;
  const std::size_t d_byte = c_byte + pointer_bytes;
  const std::size_t lda_byte = d_byte + pointer_bytes;
  const std::size_t ldb_byte = lda_byte + stride_bytes;
  const std::size_t ldc_byte = ldb_byte + stride_bytes;
  const std::size_t ldd_byte = ldc_byte + stride_bytes;
  const std::size_t byte_count = ldd_byte + stride_bytes;
  std::vector<char> staging(byte_count);
  std::memcpy(staging.data(), coords.data(), coord_bytes);
  std::memcpy(staging.data() + a_byte, a_ptr.data(), pointer_bytes);
  std::memcpy(staging.data() + b_byte, b_ptr.data(), pointer_bytes);
  std::memcpy(staging.data() + c_byte, c_ptr.data(), pointer_bytes);
  std::memcpy(staging.data() + d_byte, d_ptr.data(), pointer_bytes);
  std::memcpy(staging.data() + lda_byte, ld_a.data(), stride_bytes);
  std::memcpy(staging.data() + ldb_byte, ld_bv.data(), stride_bytes);
  std::memcpy(staging.data() + ldc_byte, ld_c.data(), stride_bytes);
  std::memcpy(staging.data() + ldd_byte, ld_d.data(), stride_bytes);
  // These arrays contain raw CUDA pointers already computed above, not host
  // addresses of the std::vector containers. One device allocation outlives
  // every one of its typed pointer-array views through grouped.run().

  auto metadata = torch::from_blob(
      staging.data(), {static_cast<int64_t>(byte_count)},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU)).to(packed.device());
  auto *gpu = reinterpret_cast<char*>(metadata.data_ptr());
  int blocks = G::sufficient(coords.data(), groups);
  TORCH_CHECK(blocks > 0, "CUTLASS grouped GEMM has no valid schedule");
  typename G::Arguments args(
      reinterpret_cast<cutlass::gemm::GemmCoord*>(gpu),
      groups, blocks, {1.f, 0.f},
      reinterpret_cast<Element**>(gpu + a_byte),
      reinterpret_cast<Element**>(gpu + b_byte),
      reinterpret_cast<Element**>(gpu + c_byte),
      reinterpret_cast<Element**>(gpu + d_byte),
      reinterpret_cast<int64_t*>(gpu + lda_byte),
      reinterpret_cast<int64_t*>(gpu + ldb_byte),
      reinterpret_cast<int64_t*>(gpu + ldc_byte),
      reinterpret_cast<int64_t*>(gpu + ldd_byte), coords.data());
  G grouped;
  auto status = G::can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS can_implement failed: ", static_cast<int>(status));
  size_t workspace_size = G::get_workspace_size(args);
  auto workspace = torch::empty({static_cast<int64_t>(workspace_size)},
      packed.options().dtype(torch::kUInt8));
  void* workspace_ptr = workspace_size ? workspace.data_ptr() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  status = grouped.initialize(args, workspace_ptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS initialize failed: ", static_cast<int>(status));
  status = grouped.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS launch failed: ", static_cast<int>(status));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void swiglu(torch::Tensor g, torch::Tensor h) {
  int64_t n = h.numel();
  swiglu_bf16<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(g.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), n, g.size(-1) / 2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void scatter_weighted(torch::Tensor d, torch::Tensor source,
    torch::Tensor weights, torch::Tensor valid, torch::Tensor out, int64_t K) {
  int64_t n = d.numel();
  scatter_weighted_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(d.data_ptr()), source.data_ptr<int64_t>(),
      reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()), valid.data_ptr<bool>(),
      out.data_ptr<float>(), n, d.size(-1), K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor grouped_routed(torch::Tensor packed,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor active, torch::Tensor counts) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kBFloat16 && packed.is_contiguous());
  TORCH_CHECK(packed.dim() == 2 && packed.size(1) == HDIM);
  TORCH_CHECK(w1.is_contiguous() && w2.is_contiguous() && w1.device() == packed.device());
  TORCH_CHECK(w1.sizes() == std::vector<int64_t>({256, 2 * IDIM, HDIM}),
      "R10 grouped path expects original routed w1 [E,2I,H]");
  TORCH_CHECK(w2.sizes() == std::vector<int64_t>({256, HDIM, IDIM}),
      "R10 grouped path expects original routed w2 [E,H,I]");
  TORCH_CHECK(active.is_contiguous() && counts.is_contiguous() && active.numel() == counts.numel());
  const int groups = active.numel();
  TORCH_CHECK(groups > 0 && packed.size(0) == counts.sum().item<int64_t>(),
      "Compact routing size mismatch: groups=", groups,
      ", packed.shape=", packed.sizes(), ", counts.sum=", counts.sum(),
      ", counts=", counts, ", active=", active);
  auto active_cpu = active.cpu();
  auto counts_cpu = counts.cpu();
  TORCH_CHECK(active_cpu.scalar_type() == at::kLong && counts_cpu.scalar_type() == at::kInt);
  std::vector<int64_t> experts(groups);
  std::vector<int32_t> rows(groups), row_offsets(groups);
  const int64_t* active_data = active_cpu.data_ptr<int64_t>();
  const int32_t* count_data = counts_cpu.data_ptr<int32_t>();
  int64_t total_rows = 0;
  for (int e = 0; e < groups; ++e) {
    experts[e] = active_data[e];
    rows[e] = count_data[e];
    row_offsets[e] = total_rows;
    total_rows += rows[e];
  }
  TORCH_CHECK(total_rows == packed.size(0));
  auto gu = torch::empty({total_rows, 2 * IDIM}, packed.options());
  run_one<0>(packed, w1, rows, experts, row_offsets, 2 * IDIM, HDIM, gu);
  auto hidden = torch::empty({total_rows, IDIM}, packed.options());
  swiglu(gu, hidden);
  auto down = torch::empty({total_rows, HDIM}, packed.options());
  run_one<1>(hidden, w2, rows, experts, row_offsets, HDIM, IDIM, down);
  return down;
}

torch::Tensor small_moe(torch::Tensor x, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor w1_shared, torch::Tensor w2_shared,
    torch::Tensor ids, torch::Tensor weights) {
  int T = x.size(0), K = ids.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous());
  TORCH_CHECK(x.size(1) == HDIM && w1.size(1) == 2 * IDIM && w1.size(2) == HDIM);
  TORCH_CHECK(w2.size(1) == HDIM && w2.size(2) == IDIM);
  auto hidden = torch::empty({T, K + 1, IDIM}, x.options());
  auto out = torch::empty({T, IDIM * 2}, x.options());
  auto s = at::cuda::getCurrentCUDAStream();
  small_gate_up<<<T * (K + 1) * IDIM, THREADS, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(w1_shared.data_ptr()), ids.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr()), T, K);
  small_weighted_down<<<T * IDIM * 2, THREADS, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(w2_shared.data_ptr()), ids.data_ptr<int64_t>(),
      reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("swiglu", &swiglu);
  m.def("scatter_weighted", &scatter_weighted);
  m.def("grouped_routed", &grouped_routed);
  m.def("small_moe", &small_moe);
}

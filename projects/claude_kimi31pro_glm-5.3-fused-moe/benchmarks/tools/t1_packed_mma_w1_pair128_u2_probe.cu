// R054: same paired K16 128-bit W1 loads, two-group unroll, one ordered FP32 chain.
// R051 proved removing minBlocks alone does not change the inherited instruction bodies.
// Two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.
// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.
// A has one real row + 15 zero rows. Every selected routed/shared weight enters
// an MMA. No weight/activation quantization or hidden/output caching is used.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using BF16 = __nv_bfloat16;
constexpr int E = 256;
constexpr int TOP_K = 8;
constexpr int HIDDEN = 4096;
constexpr int INTER = 2048;
constexpr int WARPS = 8;
constexpr int THREADS = WARPS * 32;
constexpr int OUTPUTS_PER_BLOCK = WARPS * 8;
static_assert(HIDDEN % OUTPUTS_PER_BLOCK == 0, "Block must not cross a route");
static_assert((TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK > 0, "Every route is launched");
constexpr int W1_PARTIAL_BYTES = 2 * (TOP_K + 1) * HIDDEN * int(sizeof(float));
constexpr int GEMV_HIDDEN_BYTES = (TOP_K + 1) * INTER * sizeof(BF16);
constexpr int GEMV_DOWN_BYTES = (TOP_K + 1) * HIDDEN * sizeof(BF16);
constexpr int GEMV_WORKSPACE_BYTES = W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;
static_assert(GEMV_WORKSPACE_BYTES == 405504, "Full partial/hidden/down workspace is mandatory");

__device__ inline void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                uint32_t b0, uint32_t b1) {
  // ABI and register counts match packaged SM80_16x8x16_F32BF16BF16F32_TN.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <bool First>
__global__ void __launch_bounds__(THREADS)
mma_kernel(const BF16* x, const BF16* hidden,
           const int64_t* expert_ids, const BF16* w1, const BF16* w2,
           const BF16* w1_shared, const BF16* w2_shared,
           float* partial, BF16* hidden_out, BF16* down) {
  constexpr int K = First ? HIDDEN : INTER;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int global_m = blockIdx.x * OUTPUTS_PER_BLOCK + warp * 8;
  const int route = global_m / HIDDEN;
  const int local_m = global_m % HIDDEN;
  const BF16* weights;
  if (route == TOP_K) {
    weights = First ? w1_shared : w2_shared;
  } else {
    const int expert = static_cast<int>(expert_ids[route]);
    weights = (First ? w1 : w2) + static_cast<int64_t>(expert) * K * HIDDEN;
  }
  // W1 is [K/32,N/8,32,2,4]; W2 remains [N/8,K/16,32,4].
  // Each W1 lane reads two exact 4-BF16 B fragments in one aligned 16-byte load.
  weights += static_cast<int64_t>(local_m / 8) * (First ? 256 : (K / 16) * 128)
             + lane * (First ? 8 : 4);
  // k_begin already selects the W1 half; do not offset x a second time.
  const BF16* input = First ? x
                            : hidden + static_cast<int64_t>(route) * INTER;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  if constexpr (First) {
    const int k_begin = blockIdx.y * (K / 2);
    const int k_end = k_begin + K / 2;
    weights += static_cast<int64_t>(blockIdx.y) * (K / 64) * (HIDDEN / 8) * 256;
    // R053 used unroll 4 and needed 44 registers. Only W1 unroll is reduced here.
    #pragma unroll 2
    for (int k = k_begin; k < k_end; k += 32) {
      // A single C chain consumes both K16 pieces in the original order. No split accumulators.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint32_t next_a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 16 + pair)) : 0u;
      const uint32_t next_a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 24 + pair)) : 0u;
      const uint4 b = __ldg(reinterpret_cast<const uint4*>(weights));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);
      mma_bf16(c0, c1, c2, c3, next_a0, 0u, next_a2, 0u, b.z, b.w);
      weights += (HIDDEN / 8) * 256;
    }
  } else {
    // Keep the R046 W2 accumulator source and schedule unchanged.
    #pragma unroll 4
    for (int k = 0; k < K; k += 16) {
      // A row q = lane/4; K column 2*(lane%4) + 8*half. Only row zero is live.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint2 b = __ldg(reinterpret_cast<const uint2*>(weights));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);
      weights += 128;
    }
  }
  // C uses the m16n8 mapping: row lane/4, column pair 2*(lane%4).
  // Only lanes 0..3 own the real row-zero and its eight columns.
  if (lane < 4) {
    if constexpr (First) {
      // Every real N column has exactly one FP32 value in each K half.
      float2 part = {c0, c1};
      // global_m already equals route * HIDDEN + local_m in this fixed grid.
      // The byte-identical half-K destination no longer keeps route alive here.
      const int offset = blockIdx.y * (TOP_K + 1) * HIDDEN + global_m + 2 * lane;
      *reinterpret_cast<float2*>(partial + offset) = part;
    } else {
      BF16 result[2] = {__float2bfloat16(c0), __float2bfloat16(c1)};
      *reinterpret_cast<uint32_t*>(down + route * HIDDEN + local_m + 2 * lane)
          = *reinterpret_cast<const uint32_t*>(result);
    }
  }
}

__global__ void w1_finish(const float* partial, BF16* hidden_out) {
  const int route = blockIdx.x;
  const float* low = partial + static_cast<int64_t>(route) * HIDDEN;
  const float* high = low + (TOP_K + 1) * HIDDEN;
  for (int col = threadIdx.x; col < INTER; col += blockDim.x) {
    // Fixed low-half-then-high-half FP32 order precedes the original epilogue.
    const float gate_fp32 = low[2 * col] + high[2 * col];
    const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];
    const float gate = __bfloat162float(__float2bfloat16(gate_fp32));
    const float up = __bfloat162float(__float2bfloat16(up_fp32));
    hidden_out[route * INTER + col]
        = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
  }
}

__global__ void combine_one(const BF16* down, const BF16* weights, BF16* output) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  __syncthreads();
  for (int col = threadIdx.x; col < HIDDEN; col += blockDim.x) {
    float sum = __bfloat162float(down[TOP_K * HIDDEN + col]);
    for (int route = 0; route < TOP_K; ++route) {
      sum += __bfloat162float(down[route * HIDDEN + col]) * route_weights[route];
    }
    output[col] = __float2bfloat16(sum);
  }
}

torch::Tensor fragment_pack_one(const torch::Tensor& source, int64_t k) {
  TORCH_CHECK(source.is_cuda() && source.is_contiguous()
              && source.scalar_type() == at::kBFloat16 && source.dim() == 3,
              "fragment packing requires contiguous CUDA BF16 [E/1,K,M]");
  TORCH_CHECK(source.size(1) == k && source.size(2) == HIDDEN
              && (source.size(0) == E || source.size(0) == 1),
              "Unexpected source weight shape");
  if (k == HIDDEN) {
    // Source: [E,K32,K16piece,K8half,Kpair,Kinner,Ntile,Ncolumn].
    // [Ncolumn,Kpair] -> lane; [K16piece,K8half,Kinner] -> [piece,four BF16].
    // Both four-BF16 groups are contiguous within one aligned 128-bit lane load.
    auto view = source.reshape({source.size(0), k / 32, 2, 2, 4, 2, HIDDEN / 8, 8});
    return view.permute({0, 1, 6, 7, 4, 2, 3, 5}).contiguous()
        .reshape({source.size(0), k / 32, HIDDEN / 8, 32, 2, 4});
  }
  auto view = source.reshape({source.size(0), k / 16, 2, 4, 2, HIDDEN / 8, 8});
  // W2 retains [column,pair,half,inner] -> [lane,four BF16], with N-major K16 tiles.
  return view.permute({0, 5, 1, 6, 3, 2, 4}).contiguous()
      .reshape({source.size(0), HIDDEN / 8, k / 16, 32, 4});
}

std::vector<torch::Tensor> pack_weights(const torch::Tensor& w1, const torch::Tensor& w2,
                                        const torch::Tensor& w1s, const torch::Tensor& w2s) {
  const c10::cuda::CUDAGuard guard(w1.device());
  return {fragment_pack_one(w1, HIDDEN), fragment_pack_one(w2, INTER),
          fragment_pack_one(w1s, HIDDEN), fragment_pack_one(w2s, INTER)};
}

void validate_fragment_weights(const torch::Tensor& weight, int k, bool shared) {
  const std::vector<int64_t> expected = k == HIDDEN
      ? std::vector<int64_t>{shared ? 1 : E, k / 32, HIDDEN / 8, 32, 2, 4}
      : std::vector<int64_t>{shared ? 1 : E, HIDDEN / 8, k / 16, 32, 4};
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous()
              && weight.scalar_type() == at::kBFloat16 && weight.sizes() == expected,
              "Invalid paired fragment-packed weight");
  if (k == HIDDEN) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "W1 packed weights must be 16-byte aligned for uint4 loads");
  }
}
}  // namespace

int64_t workspace_bytes() { return GEMV_WORKSPACE_BYTES; }

torch::Tensor t1_forward(const torch::Tensor& x, const torch::Tensor& expert_ids,
                         const torch::Tensor& expert_weights,
                         const torch::Tensor& w1, const torch::Tensor& w2,
                         const torch::Tensor& w1s, const torch::Tensor& w2s,
                         const torch::Tensor& workspace) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16
              && x.sizes() == std::vector<int64_t>({1, HIDDEN}),
              "Genuine contiguous T=1/H4096 BF16 required");
  TORCH_CHECK(expert_ids.is_contiguous() && expert_ids.scalar_type() == at::kLong
              && expert_ids.sizes() == std::vector<int64_t>({1, TOP_K}),
              "Eight real int64 dynamic route IDs required");
  TORCH_CHECK(expert_weights.is_contiguous() && expert_weights.scalar_type() == at::kBFloat16
              && expert_weights.sizes() == expert_ids.sizes(), "Route weight mismatch");
  validate_fragment_weights(w1, HIDDEN, false);
  validate_fragment_weights(w2, INTER, false);
  validate_fragment_weights(w1s, HIDDEN, true);
  validate_fragment_weights(w2s, INTER, true);
  TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous()
              && workspace.scalar_type() == at::kByte
              && workspace.numel() >= GEMV_WORKSPACE_BYTES, "Workspace too small");
  auto* partial = reinterpret_cast<float*>(workspace.data_ptr<uint8_t>());
  auto* hidden = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>() + W1_PARTIAL_BYTES);
  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>()
                                      + W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES);
  const auto* xp = reinterpret_cast<const BF16*>(x.data_ptr());
  const auto* ids = expert_ids.data_ptr<int64_t>();
  auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;
  mma_kernel<true><<<dim3(blocks, 2), THREADS, 0, stream>>>(
      xp, nullptr, ids,
      reinterpret_cast<const BF16*>(w1.data_ptr()), reinterpret_cast<const BF16*>(w2.data_ptr()),
      reinterpret_cast<const BF16*>(w1s.data_ptr()), reinterpret_cast<const BF16*>(w2s.data_ptr()),
      partial, hidden, down);
  w1_finish<<<TOP_K + 1, THREADS, 0, stream>>>(partial, hidden);
  mma_kernel<false><<<blocks, THREADS, 0, stream>>>(
      xp, hidden, ids,
      reinterpret_cast<const BF16*>(w1.data_ptr()), reinterpret_cast<const BF16*>(w2.data_ptr()),
      reinterpret_cast<const BF16*>(w1s.data_ptr()), reinterpret_cast<const BF16*>(w2s.data_ptr()),
      partial, hidden, down);
  auto output = torch::empty({1, HIDDEN}, x.options());
  combine_one<<<1, 256, 0, stream>>>(down,
      reinterpret_cast<const BF16*>(expert_weights.data_ptr()),
      reinterpret_cast<BF16*>(output.data_ptr()));
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}


std::vector<int64_t> mma_resource_probe() {
  cudaFuncAttributes w1{}, w2{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &w1, reinterpret_cast<const void*>(&mma_kernel<true>)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &w2, reinterpret_cast<const void*>(&mma_kernel<false>)));
  int w1_blocks = 0, w2_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &w1_blocks, reinterpret_cast<const void*>(mma_kernel<true>), THREADS, 0));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &w2_blocks, reinterpret_cast<const void*>(mma_kernel<false>), THREADS, 0));
  return {w1.numRegs, w1_blocks, static_cast<int64_t>(w1.localSizeBytes),
          static_cast<int64_t>(w1.sharedSizeBytes), w1.maxThreadsPerBlock,
          w2.numRegs, w2_blocks, static_cast<int64_t>(w2.localSizeBytes),
          static_cast<int64_t>(w2.sharedSizeBytes), w2.maxThreadsPerBlock};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes);
  m.def("resource_probe", &mma_resource_probe, "Theoretical launch-resource limits only");
  m.def("pack_weights", &pack_weights, "Deterministic weight-only BF16 B fragment permutation");
  m.def("forward", &t1_forward, "R054 T=1 BF16 MMA, W1 paired K16 128-bit/unroll-2, compact partial and fixed-order FP32 finish");
}

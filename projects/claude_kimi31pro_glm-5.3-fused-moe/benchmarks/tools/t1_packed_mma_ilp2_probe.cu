// R047 diagnostic: W1 two interleaved FP32 chains; W2/combine unchanged. real T=1 BF16 m16n8k16 with prepacked B fragments.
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
constexpr int GEMV_HIDDEN_BYTES = (TOP_K + 1) * INTER * sizeof(BF16);
constexpr int GEMV_DOWN_BYTES = (TOP_K + 1) * HIDDEN * sizeof(BF16);
constexpr int GEMV_WORKSPACE_BYTES = GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;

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
           BF16* hidden_out, BF16* down) {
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
  // Fragment tile [N/8,K/16,32,4] => each lane reads 4 BF16 = 8 B.
  // A warp's full 128 BF16 fragment is contiguous and consumed exactly once.
  weights += static_cast<int64_t>(local_m / 8) * (K / 16) * 128 + lane * 4;
  const BF16* input = First ? x : hidden + static_cast<int64_t>(route) * INTER;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  if constexpr (First) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < K; k += 32) {
      // Alternate whole 16-wide K tiles between two independent FP32 chains.
      // All original weights are read, not skipped or recombined as BF16.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint32_t a1 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 16 + pair)) : 0u;
      const uint32_t a3 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 24 + pair)) : 0u;
      const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(weights));
      const uint2 b1 = __ldg(reinterpret_cast<const uint2*>(weights + 128));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b0.x, b0.y);
      mma_bf16(d0, d1, d2, d3, a1, 0u, a3, 0u, b1.x, b1.y);
      weights += 256;
    }
    // One extra FP32 chain join before the unchanged gate/up BF16 round-trip.
    c0 += d0;
    c1 += d1;
    c2 += d2;
    c3 += d3;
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
      const float gate = __bfloat162float(__float2bfloat16(c0));
      const float up = __bfloat162float(__float2bfloat16(c1));
      hidden_out[route * INTER + local_m / 2 + lane]
          = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
    } else {
      BF16 result[2] = {__float2bfloat16(c0), __float2bfloat16(c1)};
      *reinterpret_cast<uint32_t*>(down + route * HIDDEN + local_m + 2 * lane)
          = *reinterpret_cast<const uint32_t*>(result);
    }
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
  auto view = source.reshape({source.size(0), k / 16, 2, 4, 2, HIDDEN / 8, 8});
  // k = kTile*16 + half*8 + pair*2 + inner. lane = column*4 + pair.
  // [column,pair,half,inner] flattens to [lane32, four BF16 components].
  // The two inner elements form b0, and the next two form b1 at K+8.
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
  const std::vector<int64_t> expected = {shared ? 1 : E, HIDDEN / 8, k / 16, 32, 4};
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous()
              && weight.scalar_type() == at::kBFloat16 && weight.sizes() == expected,
              "Invalid fragment-packed weight");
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
  auto* hidden = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>());
  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>() + GEMV_HIDDEN_BYTES);
  const auto* xp = reinterpret_cast<const BF16*>(x.data_ptr());
  const auto* ids = expert_ids.data_ptr<int64_t>();
  auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;
  mma_kernel<true><<<blocks, THREADS, 0, stream>>>(
      xp, nullptr, ids,
      reinterpret_cast<const BF16*>(w1.data_ptr()), reinterpret_cast<const BF16*>(w2.data_ptr()),
      reinterpret_cast<const BF16*>(w1s.data_ptr()), reinterpret_cast<const BF16*>(w2s.data_ptr()),
      hidden, down);
  mma_kernel<false><<<blocks, THREADS, 0, stream>>>(
      xp, hidden, ids,
      reinterpret_cast<const BF16*>(w1.data_ptr()), reinterpret_cast<const BF16*>(w2.data_ptr()),
      reinterpret_cast<const BF16*>(w1s.data_ptr()), reinterpret_cast<const BF16*>(w2s.data_ptr()),
      hidden, down);
  auto output = torch::empty({1, HIDDEN}, x.options());
  combine_one<<<1, 256, 0, stream>>>(down,
      reinterpret_cast<const BF16*>(expert_weights.data_ptr()),
      reinterpret_cast<BF16*>(output.data_ptr()));
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes);
  m.def("pack_weights", &pack_weights, "Deterministic weight-only BF16 B fragment permutation");
  m.def("forward", &t1_forward, "R047 T=1 BF16 MMA, W1 interleaved dual FP32 accumulators");
}

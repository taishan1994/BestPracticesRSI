// R045 diagnostic: same real T=1 BF16 work as R044, four independent warps.
// No activation/weight quantization, route approximation, answer cache,
// skipped matrix, precomputed hidden/output value, or native GEMM promotion.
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
constexpr int OUTPUTS_PER_BLOCK = 512;
constexpr int THREADS = 128;
static_assert(OUTPUTS_PER_BLOCK == THREADS * 4,
              "Exactly one four-output assignment per lane");
static_assert(HIDDEN % OUTPUTS_PER_BLOCK == 0,
              "A block must not straddle two routes");
constexpr int GEMV_HIDDEN_BYTES = (TOP_K + 1) * INTER * sizeof(BF16);
constexpr int GEMV_DOWN_BYTES = (TOP_K + 1) * HIDDEN * sizeof(BF16);
constexpr int GEMV_WORKSPACE_BYTES = GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;

template <bool First>
__global__ void __launch_bounds__(THREADS)
gemv_kernel(const BF16* x, const BF16* hidden,
            const int64_t* expert_ids,
            const BF16* w1, const BF16* w2,
            const BF16* w1_shared, const BF16* w2_shared,
            BF16* hidden_out, BF16* down) {
  constexpr int K = First ? HIDDEN : INTER;
  const int global_m = blockIdx.x * OUTPUTS_PER_BLOCK;
  const int route = global_m / HIDDEN;
  const int local_m = global_m % HIDDEN;
  const BF16* weights;
  if (route == TOP_K) {
    weights = First ? w1_shared : w2_shared;
  } else {
    const int expert = static_cast<int>(expert_ids[route]);
    const int64_t stride = static_cast<int64_t>(K) * HIDDEN;
    weights = (First ? w1 : w2) + static_cast<int64_t>(expert) * stride;
  }
  const BF16* input = First ? x : hidden + static_cast<int64_t>(route) * INTER;
  // Four independent warps each cover 128 adjacent outputs. A lane's uint2
  // contains four BF16 weights at one K; no warp/warp reduction is used.
  const BF16* weight = weights + local_m + threadIdx.x * 4;
  float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll 4
  for (int k = 0; k < K; ++k) {
    const float a = __bfloat162float(__ldg(input + k));
    uint2 packed = __ldg(reinterpret_cast<const uint2*>(weight + k * HIDDEN));
    const BF16* values = reinterpret_cast<const BF16*>(&packed);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      accumulators[j] += __bfloat162float(values[j]) * a;
    }
  }
  if constexpr (First) {
    BF16 result[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      // Same BF16 gate/up round-trip then FP32 SiLU() * up as C010/R044.
      const float gate = __bfloat162float(__float2bfloat16(accumulators[2 * j]));
      const float up = __bfloat162float(__float2bfloat16(accumulators[2 * j + 1]));
      result[j] = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
    }
    *reinterpret_cast<uint32_t*>(hidden_out + route * INTER + local_m / 2
                                 + threadIdx.x * 2)
        = *reinterpret_cast<const uint32_t*>(result);
  } else {
    BF16 result[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) result[j] = __float2bfloat16(accumulators[j]);
    *reinterpret_cast<uint2*>(down + route * HIDDEN + local_m + threadIdx.x * 4)
        = *reinterpret_cast<const uint2*>(result);
  }
}

__global__ void combine_one(const BF16* down, const BF16* weights, BF16* output) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) {
    route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  }
  __syncthreads();
  for (int col = threadIdx.x; col < HIDDEN; col += blockDim.x) {
    float sum = __bfloat162float(down[TOP_K * HIDDEN + col]);
    // Preserve the original order: shared first, then eight routed terms.
    for (int route = 0; route < TOP_K; ++route) {
      sum += __bfloat162float(down[route * HIDDEN + col]) * route_weights[route];
    }
    output[col] = __float2bfloat16(sum);
  }
}

void validate_weights(const torch::Tensor& weight, bool w1, bool shared) {
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous()
              && weight.scalar_type() == at::kBFloat16, "Invalid packed weight");
  const std::vector<int64_t> shape = w1
      ? std::vector<int64_t>{shared ? 1 : E, HIDDEN, HIDDEN}
      : std::vector<int64_t>{shared ? 1 : E, INTER, HIDDEN};
  TORCH_CHECK(weight.sizes() == shape, "Unexpected packed weight shape");
}
}

int64_t workspace_bytes() { return GEMV_WORKSPACE_BYTES; }

torch::Tensor t1_forward(const torch::Tensor& x, const torch::Tensor& expert_ids,
                         const torch::Tensor& expert_weights,
                         const torch::Tensor& w1, const torch::Tensor& w2,
                         const torch::Tensor& w1_shared, const torch::Tensor& w2_shared,
                         const torch::Tensor& workspace) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "x must be contiguous CUDA BF16");
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.size(1) == HIDDEN,
              "This probe is only for genuine T=1, H=4096");
  TORCH_CHECK(expert_ids.is_contiguous() && expert_ids.scalar_type() == at::kLong
              && expert_ids.sizes() == std::vector<int64_t>({1, TOP_K}),
              "Eight real route IDs required");
  TORCH_CHECK(expert_weights.is_contiguous() && expert_weights.scalar_type() == at::kBFloat16
              && expert_weights.sizes() == expert_ids.sizes(), "Route weight shape mismatch");
  validate_weights(w1, true, false);
  validate_weights(w2, false, false);
  validate_weights(w1_shared, true, true);
  validate_weights(w2_shared, false, true);
  TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous()
              && workspace.scalar_type() == at::kByte
              && workspace.numel() >= GEMV_WORKSPACE_BYTES, "GEMV workspace too small");
  auto* hidden = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>());
  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>() + GEMV_HIDDEN_BYTES);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const BF16*>(x.data_ptr());
  const auto* ids = expert_ids.data_ptr<int64_t>();
  const auto* w1p = reinterpret_cast<const BF16*>(w1.data_ptr());
  const auto* w2p = reinterpret_cast<const BF16*>(w2.data_ptr());
  const auto* w1s = reinterpret_cast<const BF16*>(w1_shared.data_ptr());
  const auto* w2s = reinterpret_cast<const BF16*>(w2_shared.data_ptr());
  constexpr int tiles = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;
  gemv_kernel<true><<<tiles, THREADS, 0, stream>>>(
      xp, nullptr, ids, w1p, w2p, w1s, w2s, hidden, down);
  gemv_kernel<false><<<tiles, THREADS, 0, stream>>>(
      xp, hidden, ids, w1p, w2p, w1s, w2s, hidden, down);
  torch::Tensor output = torch::empty({1, HIDDEN}, x.options());
  combine_one<<<1, 256, 0, stream>>>(
      down, reinterpret_cast<const BF16*>(expert_weights.data_ptr()),
      reinterpret_cast<BF16*>(output.data_ptr()));
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes);
  m.def("forward", &t1_forward, "R045 real dynamic-route four-warp BF16 T=1 GEMV probe");
}

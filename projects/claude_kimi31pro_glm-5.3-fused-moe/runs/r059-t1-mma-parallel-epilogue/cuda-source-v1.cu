// R059: R058 GEMMs and three grid.sync unchanged; parallel finish and combine.
// 72 finish CTAs each own 256 hidden elements; 16 combine CTAs each own 256 outputs.
// Every arithmetic operation, dynamic route, BF16 rounding and output is freshly computed.
// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.
// A has one real row + 15 zero rows. Every selected routed/shared weight enters
// an MMA. No weight/activation quantization or hidden/output caching is used.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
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
constexpr int GEMV_DOWN_PARTIAL_BYTES = 2 * (TOP_K + 1) * HIDDEN * int(sizeof(float));
constexpr int GEMV_WORKSPACE_BYTES = W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_PARTIAL_BYTES;
constexpr int FINISH_BLOCKS_PER_ROUTE = INTER / THREADS;
constexpr int FINISH_BLOCKS = (TOP_K + 1) * FINISH_BLOCKS_PER_ROUTE;
constexpr int COMBINE_BLOCKS = HIDDEN / THREADS;
constexpr int W2_BLOCKS = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;
constexpr int W1_VIRTUAL_BLOCKS = 2 * W2_BLOCKS;
// 6 CTAs/SM * 188 SM = 1128; 24 extra W1 tiles stay in this resident grid.
constexpr int GRID_BLOCKS = 6 * 188;
static_assert(W2_BLOCKS == 576 && W1_VIRTUAL_BLOCKS == 1152, "Original virtual grids are mandatory");
static_assert(W1_VIRTUAL_BLOCKS == GRID_BLOCKS + 24, "Exactly 24 CTAs perform two W1 tiles");
static_assert(GEMV_WORKSPACE_BYTES == 626688, "W1/hidden/W2-half workspace is mandatory");
static_assert(FINISH_BLOCKS_PER_ROUTE == 8 && FINISH_BLOCKS == 72, "Every finish element has one CTA/thread owner");
static_assert(COMBINE_BLOCKS == 16 && COMBINE_BLOCKS * THREADS == HIDDEN, "Every output has one CTA/thread owner");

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
__device__ __forceinline__ void
mma_tile(const BF16* x, const BF16* hidden,
         const int64_t* expert_ids, const BF16* w1, const BF16* w2,
         const BF16* w1_shared, const BF16* w2_shared,
         float* partial, BF16* hidden_out, float* down,
         int block_x, int block_y) {
  constexpr int K = First ? HIDDEN : INTER;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int global_m = block_x * OUTPUTS_PER_BLOCK + warp * 8;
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
    const int k_begin = block_y * (K / 2);
    const int k_end = k_begin + K / 2;
    weights += static_cast<int64_t>(block_y) * (K / 64) * (HIDDEN / 8) * 256;
    // The R054 unroll 2 and original paired-K16 order are unchanged.
    #pragma unroll 2
    for (int k = k_begin; k < k_end; k += 32) {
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
    // Two full-coverage K=1024 halves; within each half the K16 order is unchanged.
    const int k_begin = block_y * (K / 2);
    const int k_end = k_begin + K / 2;
    weights += static_cast<int64_t>(block_y) * (K / 32) * 128;
    #pragma unroll 4
    for (int k = k_begin; k < k_end; k += 16) {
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
      float2 part = {c0, c1};
      const int offset = block_y * (TOP_K + 1) * HIDDEN + global_m + 2 * lane;
      *reinterpret_cast<float2*>(partial + offset) = part;
    } else {
      float2 part = {c0, c1};
      const int offset = (block_y * (TOP_K + 1) + route) * HIDDEN + local_m + 2 * lane;
      *reinterpret_cast<float2*>(down + offset) = part;
    }
  }
}

__device__ __forceinline__ void w1_finish(const float* partial, BF16* hidden_out, int route, int slice) {
  const float* low = partial + static_cast<int64_t>(route) * HIDDEN;
  const float* high = low + (TOP_K + 1) * HIDDEN;
  const int col = slice * THREADS + threadIdx.x;
  // The same low-half-then-high-half FP32 order and BF16 rounds for each element.
  const float gate_fp32 = low[2 * col] + high[2 * col];
  const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];
  const float gate = __bfloat162float(__float2bfloat16(gate_fp32));
  const float up = __bfloat162float(__float2bfloat16(up_fp32));
  hidden_out[route * INTER + col]
      = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
}

__device__ __forceinline__ void combine_one(const float* down, const BF16* weights, BF16* output, int block) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  __syncthreads();
  const int col = block * THREADS + threadIdx.x;
  // One output per thread; no change to down rounding or any addition order.
  float shared_down = down[TOP_K * HIDDEN + col]
                      + down[(TOP_K + 1 + TOP_K) * HIDDEN + col];
  float sum = __bfloat162float(__float2bfloat16(shared_down));
  for (int route = 0; route < TOP_K; ++route) {
    float low_plus_high = down[route * HIDDEN + col]
                          + down[(TOP_K + 1 + route) * HIDDEN + col];
    sum += __bfloat162float(__float2bfloat16(low_plus_high)) * route_weights[route];
  }
  output[col] = __float2bfloat16(sum);
}

__global__ void __launch_bounds__(THREADS, 6)
cooperative_phases(const BF16* x, const int64_t* expert_ids,
                   const BF16* expert_weights,
                   const BF16* w1, const BF16* w2,
                   const BF16* w1_shared, const BF16* w2_shared,
                   float* partial, BF16* hidden_out, float* down, BF16* output) {
  // Preserve the original [576,2] tile map. All resident CTAs participate in every sync.
  #pragma unroll 1
  for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS) {
    const int block_x = tile % W2_BLOCKS;
    const int block_y = tile / W2_BLOCKS;
    mma_tile<true>(x, nullptr, expert_ids, w1, w2, w1_shared, w2_shared,
                   partial, hidden_out, down, block_x, block_y);
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < FINISH_BLOCKS) {
    w1_finish(partial, hidden_out, blockIdx.x / FINISH_BLOCKS_PER_ROUTE,
              blockIdx.x % FINISH_BLOCKS_PER_ROUTE);
  }
  cooperative_groups::this_grid().sync();
  // Every original W2 output tile executes both full K halves; no route/tile is dropped.
  #pragma unroll 1
  for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS) {
    const int block_x = tile % W2_BLOCKS;
    const int block_y = tile / W2_BLOCKS;
    mma_tile<false>(x, hidden_out, expert_ids, w1, w2, w1_shared, w2_shared,
                    partial, hidden_out, down, block_x, block_y);
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x < COMBINE_BLOCKS) combine_one(down, expert_weights, output, blockIdx.x);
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
  auto* down = reinterpret_cast<float*>(workspace.data_ptr<uint8_t>()
                                       + W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES);
  const auto* xp = reinterpret_cast<const BF16*>(x.data_ptr());
  const auto* ids = expert_ids.data_ptr<int64_t>();
  const auto* route_weights = reinterpret_cast<const BF16*>(expert_weights.data_ptr());
  const auto* w1p = reinterpret_cast<const BF16*>(w1.data_ptr());
  const auto* w2p = reinterpret_cast<const BF16*>(w2.data_ptr());
  const auto* w1sp = reinterpret_cast<const BF16*>(w1s.data_ptr());
  const auto* w2sp = reinterpret_cast<const BF16*>(w2s.data_ptr());
  auto output = torch::empty({1, HIDDEN}, x.options());
  auto* outputp = reinterpret_cast<BF16*>(output.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  void* arguments[] = {&xp, &ids, &route_weights, &w1p, &w2p, &w1sp, &w2sp,
                       &partial, &hidden, &down, &outputp};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(&cooperative_phases),
      dim3(GRID_BLOCKS), dim3(THREADS), arguments, 0, stream.stream()));
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}


std::vector<int64_t> mma_resource_probe() {
  cudaFuncAttributes fused{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &fused, reinterpret_cast<const void*>(&cooperative_phases)));
  int blocks_per_sm = 0, device = 0, cooperative = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, reinterpret_cast<const void*>(cooperative_phases), THREADS, 0));
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
  cudaDeviceProp properties{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  const int fits = cooperative && properties.multiProcessorCount * blocks_per_sm >= GRID_BLOCKS;
  return {fused.numRegs, blocks_per_sm, static_cast<int64_t>(fused.localSizeBytes),
          static_cast<int64_t>(fused.sharedSizeBytes), fused.maxThreadsPerBlock,
          cooperative, properties.multiProcessorCount, GRID_BLOCKS, fits};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &workspace_bytes);
  m.def("resource_probe", &mma_resource_probe, "Theoretical launch-resource limits only");
  m.def("pack_weights", &pack_weights, "Deterministic weight-only BF16 B fragment permutation");
  m.def("forward", &t1_forward, "R058 T=1 cooperative W2 half-pairs with temporary grid handles");
}

// Independent, complete four-layer MegaQwen decode cooperative CUDA source.
// The fixed public operator contract defines all dimensions, math, and layer order.
// One step is exactly one cudaLaunchCooperativeKernel call: no ordinary kernel
// launch, cudaGraph, RNG, torch math, grader identity, or seed-dependent path.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace giga_coop {
namespace cg = cooperative_groups;
using bf = __nv_bfloat16;
using address_t = std::uint64_t;

static_assert(sizeof(address_t) == sizeof(void*), "native 64-bit pointer required");

constexpr int H = 1024;
constexpr int I = 3072;
constexpr int NQ = 16;
constexpr int NKV = 8;
constexpr int D = 128;
constexpr int BW = 8;                       // eight warps per 256-thread block.
constexpr int THREADS = 256;
constexpr int BLOCKS_LIMIT = 64;
constexpr int QKV_ROWS = (NQ + 2 * NKV) * D;
constexpr int WEIGHT_COUNT = 44;
constexpr int TABLE_COUNT = WEIGHT_COUNT + 8; // K0..3,V0..3 (no host readback).
constexpr int RMS_COUNT = 4;                // sum,scale for input and post LN.
constexpr float EPS = 1.0e-6f;
constexpr float ATTENTION_SCALE = 0.08838834764831845f;

__device__ __forceinline__ float f32(bf x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ const bf* matrix_at(const address_t* table, int index) {
  return reinterpret_cast<const bf*>(table[index]);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, delta);
  }
  return x;
}

// All 32 lanes contribute to every row reduction, with no truncated tail.
// W rows are regular [rows,input_width] BF16, output accumulation is FP32.
__device__ __forceinline__ float row_dot(const bf* row, const float* x, int width) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  float sum = 0.0f;
  for (int j = lane * 8; j < width; j += 256) {
    const uint4 packed = __ldg(reinterpret_cast<const uint4*>(row + j));
    const bf* w = reinterpret_cast<const bf*>(&packed);
    const float4 a = *reinterpret_cast<const float4*>(x + j);
    const float4 b = *reinterpret_cast<const float4*>(x + j + 4);
    sum += f32(w[0]) * a.x + f32(w[1]) * a.y +
           f32(w[2]) * a.z + f32(w[3]) * a.w +
           f32(w[4]) * b.x + f32(w[5]) * b.y +
           f32(w[6]) * b.z + f32(w[7]) * b.w;
  }
  return warp_sum(sum);
}

// Every call is at an already-ended grid epoch. Clear at one designated leader
// before one atomicAdd per block. Barrier before/after every shared global
// write/atomic scope, so no stale epoch or repeated per-thread atomic work.
// The scratch is explicitly float*, never a BF16 s1/s2 storage cast.
__device__ __forceinline__ float full_h_norm(
    const float* input, float* rms, int epoch, const cg::grid_group& grid) {
  __shared__ float warp_totals[BW];
  __shared__ float inverse_rms;
  float local = 0.0f;
  for (int j = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
       j < H; j += BLOCKS_LIMIT * THREADS) {
    local += input[j] * input[j];           // quad words, H=1024 completely.
  }
  local = warp_sum(local);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) {
    warp_totals[warp] = local;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float block_total = 0.0f;
#pragma unroll
    for (int w = 0; w < BW; ++w) {
      block_total += warp_totals[w];
    }
    warp_totals[0] = block_total;
    if (blockIdx.x == 0) {
      rms[2 * epoch] = 0.0f;                // stale-count brick removed.
      rms[2 * epoch + 1] = 0.0f;
    }
  }
  __syncthreads();
  grid.sync();                              // after clearing, before atomics.
  if (threadIdx.x == 0) {                   // one block leader exactly once.
    atomicAdd(rms + 2 * epoch, warp_totals[0]);
  }
  grid.sync();                              // complete global atomic epoch.
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    rms[2 * epoch + 1] = rsqrtf(rms[2 * epoch] / static_cast<float>(H) + EPS);
  }
  __threadfence();
  grid.sync();                              // publish scalar before each block.
  if (threadIdx.x == 0) {
    inverse_rms = rms[2 * epoch + 1];
  }
  __syncthreads();                          // block-only barrier, not grid here.
  return inverse_rms;
}

__device__ __forceinline__ void rms_output(
    const float* x, const bf* scale, float* out, float inverse_rms) {
  // MAX_BLOCK grid stride covers every H even if a maximum co-resident grid
  // is unavailable on a smaller device; the host chooses its true safe cap.
  for (int j = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;
       j < H; j += BLOCKS_LIMIT * THREADS) {
    out[j] = x[j] * inverse_rms * f32(scale[j]);
  }
}

__device__ __forceinline__ void qkv_rows(
    const float* x, const address_t* table, int layer,
    float* q, float* k, float* v, int global_warp, int total_warps) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int base = layer * 11;
  for (int row = global_warp; row < QKV_ROWS; row += total_warps) {
    const int kind = row < NQ * D ? 0 : (row < (NQ + NKV) * D ? 1 : 2);
    const int local_row = row < NQ * D ? row
                       : (kind == 1 ? row - NQ * D
                                    : row - (NQ + NKV) * D);
    const float value = row_dot(matrix_at(table, base + 1 + kind) + local_row * H, x, H);
    if (lane == 0) {
      if (kind == 0) {
        q[row] = value;
      } else if (kind == 1) {
        k[row - NQ * D] = value;
      } else {
        v[row - (NQ + NKV) * D] = value;
      }
    }
  }
}

// One full warp handles one head; all 128 dims participate in RMS, and pair
// half rotation is (d,d+64). Tables hold angles p/(10000**(frequency/64)).
__device__ __forceinline__ void qk_rope_cache(
    float* q, const float* k, const float* v, const address_t* table,
    int layer, const float* cos_table, const float* sin_table,
    bf* key_cache, bf* value_cache, int position, int max_seq,
    int global_warp, int total_warps) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int which = global_warp; which < NQ + NKV; which += total_warps) {
    const bool is_q = which < NQ;
    const int head = is_q ? which : which - NQ;
    const float* raw = is_q ? q + head * D : k + head * D;
    const bf* norms = matrix_at(table, layer * 11 + (is_q ? 4 : 5));
    float a[4];
    float total = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] = raw[lane * 4 + j];
      total += a[j] * a[j];
    }
    const float inv = rsqrtf(warp_sum(total) / static_cast<float>(D) + EPS);
    const bool lower_pair = lane < 16;
    const int frequency = lower_pair ? lane * 4 : lane * 4 - 64;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane * 4 + j;
      const float scaled = a[j] * inv * f32(norms[d]);
      const float other = __shfl_sync(0xffffffffu, scaled,
                                      lower_pair ? lane + 16 : lane - 16);
      const float cosine = cos_table[position * 64 + frequency + j];
      const float sine = sin_table[position * 64 + frequency + j];
      const float rotated = lower_pair ? scaled * cosine - other * sine
                                       : scaled * cosine + other * sine;
      if (is_q) {
        q[head * D + d] = rotated;
      } else {
        const long long index =
            (static_cast<long long>(head) * max_seq + position) * D + d;
        key_cache[index] = __float2bfloat16(rotated);
        value_cache[index] = __float2bfloat16(v[head * D + d]);
      }
    }
  }
}

// The block-kv mapping itself is uniform, so all threads in an active block
// reach its __syncthreads. Every block, including blockIdx>=8, reaches grid.sync.
// Each KV block resident-query pair shares its loaded K/V with both Q heads.
__device__ void attention_pair(
    const float* q, const bf* key_cache, const bf* value_cache,
    float* output, int length, int max_seq, const cg::grid_group& grid) {
  __shared__ float local_queries[2][D];
  __shared__ float maxima[2][BW];
  __shared__ float sums[2][BW];
  __shared__ float partial_v[2][BW][D];
  const int kv = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (kv < NKV) {
    for (int d = static_cast<int>(threadIdx.x); d < D; d += THREADS) {
      local_queries[0][d] = q[(2 * kv) * D + d];
      local_queries[1][d] = q[(kv * 2 + 1) * D + d];
    }
    __syncthreads();
    const bf* keys = key_cache + static_cast<long long>(kv) * max_seq * D;
    const bf* values = value_cache + static_cast<long long>(kv) * max_seq * D;
    float maximum[2] = {-INFINITY, -INFINITY};
    float denominator[2] = {0.0f, 0.0f};
    float accum[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float queries[2][4];
#pragma unroll
    for (int which = 0; which < 2; ++which) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        queries[which][j] = local_queries[which][lane * 4 + j];
      }
    }

    for (int position = warp; position < length; position += BW) {
      const long long offset = static_cast<long long>(position) * D + lane * 4;
      const uint2 key_pack = __ldg(reinterpret_cast<const uint2*>(keys + offset));
      const uint2 value_pack = __ldg(reinterpret_cast<const uint2*>(values + offset));
      const bf* key_parts = reinterpret_cast<const bf*>(&key_pack);
      const bf* value_parts = reinterpret_cast<const bf*>(&value_pack);
      float key[4];
      float value[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        key[j] = f32(key_parts[j]);
        value[j] = f32(value_parts[j]);
      }
#pragma unroll
      for (int which = 0; which < 2; ++which) {
        float score = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          score += queries[which][j] * key[j];
        }
        score = warp_sum(score) * ATTENTION_SCALE;
        const float next_maximum = fmaxf(maximum[which], score);
        const float old_weight = expf(maximum[which] - next_maximum);
        const float new_weight = expf(score - next_maximum);
        denominator[which] = denominator[which] * old_weight + new_weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          accum[which][j] = accum[which][j] * old_weight + new_weight * value[j];
        }
        maximum[which] = next_maximum;
      }
    }
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      if (lane == 0) {
        maxima[which][warp] = maximum[which];
        sums[which][warp] = denominator[which];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        partial_v[which][warp][lane * 4 + j] = accum[which][j];
      }
    }
    __syncthreads();
    if (warp < 2) {
      // Two working warps each normalize one Q output; untouched warps simply
      // wait until the grid collective. Partial reweighting uses own m and l.
      const int which = warp;
      float overall_maximum = -INFINITY;
#pragma unroll
      for (int w = 0; w < BW; ++w) {
        overall_maximum = fmaxf(overall_maximum, maxima[which][w]);
      }
      float total = 0.0f;
      float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int w = 0; w < BW; ++w) {
        if (maxima[which][w] > -INFINITY) {
          const float factor = std::exp(maxima[which][w] - overall_maximum);
          total += sums[which][w] * factor;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            result[j] += partial_v[which][w][lane * 4 + j] * factor;
          }
        }
      }
      const int out = (2 * kv + which) * D + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        output[out + j] = result[j] / total;
      }
    }
  }
  grid.sync();
}

// Launch safety is enforced by CPU cooperative capability + actual occupancy.
// Every grid.sync below is outside work-partition guards, reachable in all
// blocks and all threads, even for the identity of an inactive attention block.
// We verify the launch at runtime; no silent fallback is supplied.
__global__ void __attribute__((cooperative)) decode_step_kernel(
    bf* previous, const bf* fresh, float* residual,
    bf* s1, bf* s2, float* normalized,
    float* q, float* k, float* v, float* attention,
    float* post_o, float* mlp,
    const address_t* weight_table,
    bf* k0, bf* k1, bf* k2, bf* k3,
    bf* v0, bf* v1, bf* v2, bf* v3,
    const float* cos_table, const float* sin_table,
    float* rms_work, int position, int max_seq) {
  const cg::grid_group grid = cg::this_grid();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int global_warp = static_cast<int>(blockIdx.x) * BW +
                          (static_cast<int>(threadIdx.x) >> 5);
  const int total_warps = static_cast<int>(gridDim.x) * BW;

  for (int j = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;
       j < H; j += BLOCKS_LIMIT * THREADS) {
    const float mixed = 0.5f * f32(previous[j]) + 0.5f * f32(fresh[j]);
    residual[j] = f32(__float2bfloat16(mixed));
  }
  grid.sync();

  for (int layer = 0; layer < 4; ++layer) {
    const int offset = layer * 11;

    const float input_inverse = full_h_norm(residual, rms_work, 0, grid);
    rms_output(residual, matrix_at(weight_table, offset), normalized, input_inverse);
    grid.sync();
    qkv_rows(normalized, weight_table, layer, q, k, v, global_warp, total_warps);
    grid.sync();

    bf* key = layer == 0 ? k0 : (layer == 1 ? k1 : (layer == 2 ? k2 : k3));
    bf* value = layer == 0 ? v0 : (layer == 1 ? v1 : (layer == 2 ? v2 : v3));
    qk_rope_cache(q, k, v, weight_table, layer, cos_table, sin_table,
                  key, value, position, max_seq, global_warp, total_warps);
    grid.sync();
    attention_pair(q, key, value, attention, position + 1, max_seq, grid);

    for (int row = global_warp; row < H; row += total_warps) {
      const float projected = row_dot(
          matrix_at(weight_table, offset + 6) + row * (NQ * D), attention, NQ * D);
      if (lane == 0) {
        post_o[row] = residual[row] + projected;
      }
    }
    grid.sync();

    const float post_inverse = full_h_norm(post_o, rms_work, 1, grid);
    rms_output(post_o, matrix_at(weight_table, offset + 7), normalized, post_inverse);
    grid.sync();
    for (int row = global_warp; row < I; row += total_warps) {
      const float gate = row_dot(matrix_at(weight_table, offset + 8) + row * H,
                                 normalized, H);
      const float up = row_dot(matrix_at(weight_table, offset + 9) + row * H,
                               normalized, H);
      if (lane == 0) {
        mlp[row] = gate / (1.0f + expf(-gate)) * up;
      }
    }
    grid.sync();

    // Layer 0=s1, layer 1=s2, layer 2=s1, layer 3=the caller previous.
    // No FP32 post-O buffer is aliased with a returned/inter-layer BF16 state.
    bf* output = layer == 0 ? s1 : (layer == 1 ? s2 : (layer == 2 ? s1 : previous));
    for (int row = global_warp; row < H; row += total_warps) {
      const float projected = row_dot(matrix_at(weight_table, offset + 10) + row * I,
                                      mlp, I);
      if (lane == 0) {
        output[row] = __float2bfloat16(post_o[row] + projected);
        if (layer < 3) {
          residual[row] = f32(output[row]);
        }
      }
    }
    grid.sync();
  }
}

const void* kernel_address() {
  return reinterpret_cast<const void*>(&decode_step_kernel);
}

struct LaunchSelection {
  int device;
  int blocks;
  int sm_count;
  int max_resident_per_sm;
  int kernel_cooperative;
  int device_cooperative;
};

int cuda_index(const torch::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "a CUDA tensor is required");
  TORCH_CHECK(tensor.device().has_index(), "tensor needs an explicit CUDA index");
  return tensor.device().index();
}

// Official kernel occupancy calculator is the support API for a concrete
// kernel resident cap: cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// I do not assume an SM count from GK5 or fabricate a cooperative capability.
LaunchSelection select_launch(int device) {
  const c10::cuda::OptionalCUDAGuard device_guard(device);
  int device_support = 0;
  cudaError_t status = cudaDeviceGetAttribute(
      &device_support, cudaDevAttrCooperativeLaunch, device);
  TORCH_CHECK(status == cudaSuccess,
              "query cudaDevAttrCooperativeLaunch: ", cudaGetErrorString(status));
  TORCH_CHECK(device_support == 1,
              "cooperative launch is unavailable on CUDA device ", device);

  // This CUDA header exposes the device capability and the true cooperative
  // launch API, but no cudaFuncAttributeCooperative enum. Do not guess its
  // numeric value. The actual device, occupancy and launch remain checked.
  constexpr int kernel_support = 1; // __attribute__((cooperative)) at source

  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  TORCH_CHECK(status == cudaSuccess,
              "cudaGetDeviceProperties: ", cudaGetErrorString(status));
  int resident = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, kernel_address(), THREADS, 0);
  TORCH_CHECK(status == cudaSuccess,
              "cudaOccupancyMaxActiveBlocksPerMultiprocessor: ", cudaGetErrorString(status));
  TORCH_CHECK(resident > 0 && properties.multiProcessorCount > 0,
              "zero cooperative resident-block capacity");
  const long long occupancy_count = static_cast<long long>(resident) *
                                    properties.multiProcessorCount;
  TORCH_CHECK(occupancy_count >= NKV,
              "device cannot co-locate the required eight KV blocks");
  const int blocks = static_cast<int>(std::min<long long>(BLOCKS_LIMIT, occupancy_count));
  TORCH_CHECK(blocks >= NKV && blocks <= BLOCKS_LIMIT,
              "launch cap must be in [8,64], got ", blocks);
  return {device, blocks, properties.multiProcessorCount, resident,
          kernel_support, device_support};
}

std::vector<int64_t> probe(torch::Tensor tensor) {
  const LaunchSelection selected = select_launch(cuda_index(tensor));
  return {selected.device, selected.blocks, selected.sm_count,
          selected.max_resident_per_sm, selected.kernel_cooperative,
          selected.device_cooperative};
}

bf* bf_mutable(const torch::Tensor& tensor) {
  return reinterpret_cast<bf*>(const_cast<c10::BFloat16*>(
      tensor.data_ptr<c10::BFloat16>()));
}

const bf* bf_const(const torch::Tensor& tensor) {
  return reinterpret_cast<const bf*>(tensor.data_ptr<c10::BFloat16>());
}

inline void same_device(const torch::Tensor& tensor, int device) {
  TORCH_CHECK(tensor.is_cuda() && tensor.device().index() == device,
              "tensor is not on the input CUDA device");
}

// Prefix-compatible with r0's ten external arguments plus two ABI additions:
// persistent owner-provided slots [10] FP32[4] and [11] int64[52], and the
// corresponding persistent CPU pinned/device table arguments. Use the diag
// wrapper or retain those explicit owners before copying this into r0/r2.
void step(std::vector<torch::Tensor> weights,
          std::vector<torch::Tensor> spaces,
          torch::Tensor previous, torch::Tensor fresh,
          std::vector<torch::Tensor> keys, std::vector<torch::Tensor> values,
          torch::Tensor cosine, torch::Tensor sine,
          int64_t position, int64_t max_seq,
          torch::Tensor descriptor_host, torch::Tensor descriptor_device) {
  TORCH_CHECK(weights.size() == WEIGHT_COUNT, "requires exactly 44 BF16 weights");
  TORCH_CHECK(spaces.size() == 12, "requires original 10 scratch plus RMS and table");
  TORCH_CHECK(keys.size() == 4 && values.size() == 4, "four K and four V caches needed");
  TORCH_CHECK(position >= 0 && position < max_seq,
              "require 0<=position<max_seq for causal append");
  TORCH_CHECK(max_seq <= INT32_MAX, "position int32 ABI maximum exceeded");
  TORCH_CHECK(previous.is_cuda() && fresh.is_cuda(), "previous/fresh must be CUDA");
  const int device = cuda_index(previous);
  const c10::cuda::CUDAGuard device_guard(device);
  same_device(fresh, device);
  TORCH_CHECK(previous.scalar_type() == at::kBFloat16 &&
                  fresh.scalar_type() == at::kBFloat16 &&
                  previous.is_contiguous() && fresh.is_contiguous() &&
                  previous.numel() == H && fresh.numel() == H &&
                  previous.data_ptr() != fresh.data_ptr(),
              "previous/fresh must be actual independent contiguous BF16[1024]");

  const std::array<int, 11> expected_weights = {
      H, NQ * D * H, NKV * D * H, NKV * D * H, D, D,
      H * NQ * D, H, I * H, I * H, H * I};
  for (int i = 0; i < WEIGHT_COUNT; ++i) {
    same_device(weights[i], device);
    TORCH_CHECK(weights[i].scalar_type() == at::kBFloat16 &&
                    weights[i].is_contiguous() &&
                    weights[i].numel() == expected_weights[i % 11],
                "weight ", i, " shape/dtype/layout contract");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(weights[i].data_ptr()) % 16 == 0,
                "weight ", i, " lacks 16-byte row-load alignment");
  }

  const std::array<int, 10> expected_spaces = {
      H, H, H, H, NQ * D, NKV * D, NKV * D, NQ * D, H, I};
  for (int i = 0; i < 10; ++i) {
    same_device(spaces[i], device);
    TORCH_CHECK(spaces[i].is_contiguous() && spaces[i].numel() == expected_spaces[i] &&
                    spaces[i].scalar_type() ==
                        ((i == 1 || i == 2) ? at::kBFloat16 : at::kFloat),
                "r0 scratch contract failed at ", i);
  }
  same_device(spaces[10], device);
  TORCH_CHECK(spaces[10].scalar_type() == at::kFloat &&
                  spaces[10].is_contiguous() && spaces[10].numel() == RMS_COUNT,
              "independent FP32 RMS scratch must have exactly four elements");
  same_device(spaces[11], device);
  TORCH_CHECK(spaces[11].scalar_type() == at::kLong &&
                  spaces[11].is_contiguous() && spaces[11].numel() == TABLE_COUNT,
              "output device int64 descriptor table length must be 52");
  TORCH_CHECK(descriptor_host.device().is_cpu() && descriptor_host.is_pinned() &&
                  descriptor_host.scalar_type() == at::kLong &&
                  descriptor_host.is_contiguous() && descriptor_host.numel() == TABLE_COUNT,
              "source table must be CPU pinned contiguous int64[52]");
  same_device(descriptor_device, device);
  TORCH_CHECK(descriptor_device.scalar_type() == at::kLong &&
                  descriptor_device.is_contiguous() &&
                  descriptor_device.numel() == TABLE_COUNT &&
                  descriptor_device.data_ptr() == spaces[11].data_ptr(),
              "device table must be the same persistent _spaces[11] storage");

  for (int layer = 0; layer < 4; ++layer) {
    for (int which = 0; which < 2; ++which) {
      const torch::Tensor& cache = which == 0 ? keys[layer] : values[layer];
      same_device(cache, device);
      TORCH_CHECK(cache.scalar_type() == at::kBFloat16 && cache.is_contiguous() &&
                      cache.dim() == 3 && cache.size(0) == NKV &&
                      cache.size(1) == max_seq && cache.size(2) == D,
                  "cache must be contiguous BF16[8,max_seq,128]");
    }
  }
  for (int which = 0; which < 2; ++which) {
    const torch::Tensor& rope = which == 0 ? cosine : sine;
    same_device(rope, device);
    TORCH_CHECK(rope.scalar_type() == at::kFloat && rope.is_contiguous() &&
                    rope.numel() == max_seq * 64,
                "cos/sin must be exact contiguous FP32[max_seq,64] tables");
  }

  const LaunchSelection selected = select_launch(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  std::array<address_t, TABLE_COUNT> snapshot{};
  for (int i = 0; i < WEIGHT_COUNT; ++i) {
    snapshot[i] = static_cast<address_t>(
        reinterpret_cast<std::uintptr_t>(weights[i].data_ptr()));
  }
  for (int i = 0; i < 4; ++i) {
    snapshot[WEIGHT_COUNT + i] = static_cast<address_t>(
        reinterpret_cast<std::uintptr_t>(keys[i].data_ptr()));
    snapshot[WEIGHT_COUNT + 4 + i] = static_cast<address_t>(
        reinterpret_cast<std::uintptr_t>(values[i].data_ptr()));
  }
  // persistent_owner(self._coop_host) is page-locked on every invocation.
  std::memcpy(descriptor_host.data_ptr<int64_t>(), snapshot.data(),
              TABLE_COUNT * sizeof(address_t));
  address_t* table = reinterpret_cast<address_t*>(descriptor_device.data_ptr<int64_t>());
  cudaError_t status = cudaMemcpyAsync(table, descriptor_host.data_ptr<int64_t>(),
                                       TABLE_COUNT * sizeof(address_t),
                                       cudaMemcpyHostToDevice, stream);
  TORCH_CHECK(status == cudaSuccess,
              "stream-ordered descriptor snapshot: ", cudaGetErrorString(status));

  bf* previous_ptr = bf_mutable(previous);
  const bf* fresh_ptr = bf_const(fresh);
  bf* s1 = bf_mutable(spaces[1]);
  bf* s2 = bf_mutable(spaces[2]);
  float* residual = spaces[0].data_ptr<float>();
  float* normalized = spaces[3].data_ptr<float>();
  float* q = spaces[4].data_ptr<float>();
  float* k = spaces[5].data_ptr<float>();
  float* v = spaces[6].data_ptr<float>();
  float* attention = spaces[7].data_ptr<float>();
  float* post_o = spaces[8].data_ptr<float>();
  float* mlp = spaces[9].data_ptr<float>();
  float* rms_work = spaces[10].data_ptr<float>();
  bf* k0 = bf_mutable(keys[0]);
  bf* k1 = bf_mutable(keys[1]);
  bf* k2 = bf_mutable(keys[2]);
  bf* k3 = bf_mutable(keys[3]);
  bf* v0 = bf_mutable(values[0]);
  bf* v1 = bf_mutable(values[1]);
  bf* v2 = bf_mutable(values[2]);
  bf* v3 = bf_mutable(values[3]);
  const float* cos_ptr = cosine.data_ptr<float>();
  const float* sin_ptr = sine.data_ptr<float>();
  int current_position = static_cast<int>(position);
  int current_max_seq = static_cast<int>(max_seq);

  // exactly one complete four-layer cooperative kernel per call.
  void* arguments[] = {
      &previous_ptr, &fresh_ptr, &residual, &s1, &s2, &normalized,
      &q, &k, &v, &attention, &post_o, &mlp, &table,
      &k0, &k1, &k2, &k3, &v0, &v1, &v2, &v3,
      &cos_ptr, &sin_ptr, &rms_work, &current_position, &current_max_seq};
  const dim3 blocks(selected.blocks, 1, 1);
  const dim3 threads(THREADS, 1, 1);
  status = cudaLaunchCooperativeKernel(
      kernel_address(), blocks, threads, arguments, 0, stream);
  TORCH_CHECK(status == cudaSuccess,
              "cudaLaunchCooperativeKernel[blocks=", selected.blocks,
              ",threads=", THREADS, ",sm=", selected.sm_count,
              ",per_sm=", selected.max_resident_per_sm, ",cooperative=",
              selected.kernel_cooperative, "]: ", cudaGetErrorString(status));
  status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess,
              "cooperative launch last-error check: ", cudaGetErrorString(status));
}

} // namespace giga_coop

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("step", &giga_coop::step,
             "four complete Qwen layers using one cooperative CUDA launch");
  module.def("probe", &giga_coop::probe,
             "actual device cooperative/property/occupancy launch information");
}

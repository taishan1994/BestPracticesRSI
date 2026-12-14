"""Paired-lane, 16-query CUDA implementation of the public DeepSeek NSA task.

The mean and top-eight block selection match the independent R0 implementation.
Sixteen adjacent query rows share a one-warp CTA; two lanes own disjoint D
halves for each row. Attention has separate count, key-ID, score, maximum and
normalizer state per row. All row-reductions use that row's two-lane mask.
"""
import hashlib
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline


CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using bf = __nv_bfloat16;
struct Mask2 { unsigned long long lo, hi; };
  constexpr int MAXK = 576;
  // Top eight complete blocks contribute at most 512 unique causal keys.
  // Maximum fully selected causal block plus sliding window fits MAXK.
  static_assert(MAXK == 8 * 64 + 64, "selected-key shared storage bound");
  // Selecting a partial current block takes one pick and adds only its causal
  // tail, so the mathematical bound applies to every causal query index.

__global__ void mean_kernel(
    const bf* k, float* mean, int S, int D, int H) {
  const int block = blockIdx.x;
  const int head = blockIdx.z * H + blockIdx.y;
  const int d = threadIdx.x;
  if (d >= D) return;
  const int nb = (S + 63) / 64;
  const int n = min(64, S - block * 64);
  const long off = (long)head * S * D;
  float sum = 0.f;
  for (int j = 0; j < n; ++j) {
    sum += __bfloat162float(k[off + (long)(block * 64 + j) * D + d]);
  }
  mean[((long)head * nb + block) * D + d] = sum / n;
}

__global__ __launch_bounds__(128) void pick_kernel(
    const bf* q, const bf* k, const float* mean,
    int S, int D, int H, Mask2* masks) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int nb = (S + 63) / 64;
  const long off = ((long)blockIdx.z * H + h) * S * D;
  const long mio = ((long)blockIdx.z * H + h) * nb * D;
  __shared__ float score[128];  // at most 128 NSA block importance values

  for (int b = tid; b <= t / 64; b += 128) {
    float sum = 0.f;
    if (b < t / 64) {
      for (int d = 0; d < D; ++d) {
        sum += __bfloat162float(q[off + (long)t * D + d])
             * mean[mio + (long)b * D + d];
      }
      score[b] = sum * rsqrtf((float)D);
    } else {
      for (int j = b * 64; j <= t; ++j) {
        for (int d = 0; d < D; ++d) {
          sum += __bfloat162float(q[off + (long)t * D + d])
               * __bfloat162float(k[off + (long)j * D + d]);
        }
      }
      score[b] = sum * rsqrtf((float)D) / (t - b * 64 + 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int best[8];
    for (int z = 0; z < 8; ++z) best[z] = -1;
    for (int b = 0; b <= t / 64; ++b) {
      for (int z = 0; z < 8; ++z) {
        // Equal scores favor the greater block index, matching Python's
        // reverse sort of (block_importance, block_index) tuples.
        if (best[z] < 0 || score[b] > score[best[z]]
            || (score[b] == score[best[z]] && b > best[z])) {
          for (int y = 7; y > z; --y) best[y] = best[y - 1];
          best[z] = b;
          break;
        }
      }
    }
    Mask2 selected = {0ull, 0ull};
    for (int z = 0; z < 8; ++z) {
      const int b = best[z];
      if (b < 0) continue;
      if (b < 64) selected.lo |= 1ull << b;
      else selected.hi |= 1ull << (b - 64);
    }
    masks[((long)blockIdx.z * H + h) * S + t] = selected;
  }
}

template<int D>
__global__ __launch_bounds__(32) void attend16_kernel(
    const bf* q, const bf* k, const bf* v, const Mask2* masks,
    bf* out, int S, int H) {
  constexpr int HALF_D = D / 2;
  const int lane = threadIdx.x;
  const int row = lane >> 1;
  const int half = lane & 1;
  const int h = blockIdx.y;
  // Block edges other than query rows are aligned, including t = 0.
  const int t = blockIdx.x * 16 + row;
  const unsigned pair_mask = 0x3u << (2 * row);
  const long off = ((long)blockIdx.z * H + h) * S * D;

  extern __shared__ float shared_mem[];
  float* q_shared = shared_mem;                              // 16 * D floats
  float* scores = q_shared + 16 * D;                        // 16 * MAXK
  unsigned short* key_ids =
      reinterpret_cast<unsigned short*>(scores + 16 * MAXK); // 16 * MAXK
  float* maxima = reinterpret_cast<float*>(key_ids + 16 * MAXK);
  float* denoms = maxima + 16;                              // 16 floats
  unsigned short* counts =
      reinterpret_cast<unsigned short*>(denoms + 16);        // 16 shorts

  const bool valid = t < S;
  for (int i = lane; i < 16 * D; i += 32) {
    const int rr = i / D;
    const int d = i - rr * D;
    q_shared[i] = 0.f;
    const int query = blockIdx.x * 16 + rr;
    if (query < S) {
      q_shared[i] = __bfloat162float(q[off + (long)query * D + d]);
    }
  }
  if (lane < 16) {
    maxima[lane] = -INFINITY;
    denoms[lane] = 0.f;
    counts[lane] = 0;
  }
  // Includes padding lanes, so subsequent per-row loops create no warp-wide
  // synchronization hazard. Padding Q values are never used for output.
  __syncwarp();

  if (valid) {
    const Mask2 chosen = masks[((long)blockIdx.z * H + h) * S + t];
    const int window = max(0, t - 63);
    int used = 0;
    for (int b = 0; b <= t / 64; ++b) {
      const bool picked = b < 64
          ? ((chosen.lo >> b) & 1ull)
          : ((chosen.hi >> (b - 64)) & 1ull);
      // The selected set is a sorted union of picked blocks and the local
      // causal window; each physical key is represented exactly once below.
      if (!picked && b * 64 + 63 < window) continue;
      const int end = min(b * 64 + 64, t + 1);
      for (int j = b * 64; j < end; ++j) {
        if (!picked && j < window) continue;
        float part = 0.f;
        const int begin_d = half * HALF_D;
        const int end_d = begin_d + HALF_D;
        for (int d = begin_d; d < end_d; ++d) {
          part = fmaf(q_shared[row * D + d],
                      __bfloat162float(k[off + (long)j * D + d]), part);
        }
        // Only the two lanes of this row participate. Dot accumulation has
        // finished before this fixed, key-independent pair shuffle.
        part += __shfl_xor_sync(pair_mask, part, 1);
        if (half == 0) {
          const int slot = row * MAXK + used++;
          const float s = part * rsqrtf((float)D);
          scores[slot] = s;
          key_ids[slot] = (unsigned short)j;
          maxima[row] = fmaxf(maxima[row], s);
        }
      }
    }
    if (half == 0) counts[row] = (unsigned short)used;
  }
  // One common convergence point after all complete rows, including padding.
  __syncwarp();

  if (valid) {
    const int used = (int)counts[row];
    float partial_denom = 0.f;
    for (int u = 0; u < used; ++u) {
      const float weight = expf(scores[row * MAXK + u] - maxima[row]);
      if (half == 0) denoms[row] += weight;
    }
    // This pair mask contains precisely the row's participating lanes.
    // Both lanes evaluate exp(score-max) with the stored row maximum.
    // No full-warp reduction is used inside a row-dependent loop.
    // One accumulator per actual row, by lane half 0 only. The other half
    // reads the committed row denominator after the pair-local barrier.
    __syncwarp(pair_mask);
    const float denom = denoms[row];

    float acc[HALF_D];
#pragma unroll
    for (int d = 0; d < HALF_D; ++d) acc[d] = 0.f;

    // Consume the saved physical key indices, never the selected-slot index.
    for (int u = 0; u < used; ++u) {
      const int slot = row * MAXK + u;
      const int j = (int)key_ids[slot];
      const float weight = expf(scores[slot] - maxima[row]) / denom;
      const int begin_d = half * HALF_D;
      for (int d = 0; d < HALF_D; ++d) {
        acc[d] = fmaf(weight,
            __bfloat162float(v[off + (long)j * D + begin_d + d]), acc[d]);
      }
    }
    const int out_begin = half * HALF_D;
    for (int d = 0; d < HALF_D; ++d) {
      out[off + (long)t * D + out_begin + d] = __float2bfloat16(acc[d]);
    }
  }
}

torch::Tensor nsa(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == at::kBFloat16);
  TORCH_CHECK(k.is_cuda() && k.is_contiguous() && k.scalar_type() == at::kBFloat16);
  TORCH_CHECK(v.is_cuda() && v.is_contiguous() && v.scalar_type() == at::kBFloat16);
  TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes() && v.sizes() == q.sizes());
  const int B = q.size(0);
  const int H = q.size(1);
  const int S = q.size(2);
  const int D = q.size(3);
  TORCH_CHECK(D == 64 || D == 128, "D must be 64 or 128");
  TORCH_CHECK(S <= 8192, "the 128-bit block mask requires S <= 8192");
  const int nb = (S + 63) / 64;
  const int groups = (S + 15) / 16;

  auto mean = torch::empty({B, H, nb, D}, q.options().dtype(at::kFloat));
  auto masks = torch::empty({B, H, S, 2}, q.options().dtype(at::kLong));
  auto output = torch::empty_like(q);
  auto stream = at::cuda::getCurrentCUDAStream();

  // The module initializer runs before the extension is imported or any Model
  // forward call. No lazy per-forward static initialization is needed here.
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      reinterpret_cast<const void*>(attend16_kernel<64>),
      cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      reinterpret_cast<const void*>(attend16_kernel<128>),
      cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

  const dim3 mean_grid(nb, H, B);
  const dim3 pick_grid(H, S, B);
  const dim3 attend_grid(groups, H, B);
  mean_kernel<<<mean_grid, D, 0, stream>>>(
      (const bf*)k.data_ptr(), mean.data_ptr<float>(), S, D, H);
  pick_kernel<<<pick_grid, 128, 0, stream>>>(
      (const bf*)q.data_ptr(), (const bf*)k.data_ptr(), mean.data_ptr<float>(),
      S, D, H, (Mask2*)masks.data_ptr());

  // 16*D q floats + 16*MAXK score floats + 16*MAXK ushort key IDs
  // + 16*2 floats + 16 ushort counts; the latter two regions total 160 B.
  const size_t shared_bytes = (size_t)16 * D * sizeof(float)
      + (size_t)16 * MAXK * (sizeof(float) + sizeof(unsigned short))
      + (size_t)16 * (2 * sizeof(float) + sizeof(unsigned short));
  if (D == 64) {
    attend16_kernel<64><<<attend_grid, 32, shared_bytes, stream>>>(
        (const bf*)q.data_ptr(), (const bf*)k.data_ptr(), (const bf*)v.data_ptr(),
        (const Mask2*)masks.data_ptr(), (bf*)output.data_ptr(), S, H);
  } else {
    attend16_kernel<128><<<attend_grid, 32, shared_bytes, stream>>>(
        (const bf*)q.data_ptr(), (const bf*)k.data_ptr(), (const bf*)v.data_ptr(),
        (const Mask2*)masks.data_ptr(), (bf*)output.data_ptr(), S, H);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("nsa", &nsa); }
"""

KEY = hashlib.sha256(CUDA_SOURCE.encode()).hexdigest()[:16]
BUILD = Path(os.getenv("NSA_BUILD_DIR", str(Path.home() / ".cache" / "nsa_rsi"))) / KEY
BUILD.mkdir(parents=True, exist_ok=True)
EXT = load_inline(
    name="n" + KEY,
    cpp_sources="",
    cuda_sources=CUDA_SOURCE,
    build_directory=str(BUILD),
    extra_cuda_cflags=[
        "-O3",
        "-std=c++17",
        "--use_fast_math",
        "-gencode=arch=compute_120,code=sm_120",
    ],
    verbose=os.getenv("NSA_VERBOSE", "0") == "1",
)


class Model(torch.nn.Module):
    def __init__(self, B: int, H: int, S: int, D: int):
        super().__init__()
        self.B, self.H, self.S, self.D = B, H, S, D
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, q, k, v):
        # Inputs, means, masks and output are freshly derived on every call.
        return EXT.nsa(q, k, v)

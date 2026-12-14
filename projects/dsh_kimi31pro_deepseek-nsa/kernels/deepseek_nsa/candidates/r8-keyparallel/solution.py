"""R8: independent warp-per-query selected-key attention.

Only R6's correct pair-selection and the public NSA reference are sources for
this implementation.  One whole 32-lane warp owns one query.  Every physical
block uses sixteen adjacent lane pairs; each pair computes the SAME key's two
D halves.  Physical-block rank, not a running slot count, fixes each slot.

This is an unmeasured architecture candidate.  It has not received CUDA/GPU
validation and makes no runtime or leaderboard claim.
"""
import hashlib
import os
from pathlib import Path

import torch

SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

using bf = __nv_bfloat16;
struct Mask2 { unsigned long long lo, hi; };

__global__ void mean_kernel(
    const bf* k, float* mean, int S, int D, int H) {
  const int b = blockIdx.x;
  const int h = blockIdx.z * H + blockIdx.y;
  const int d = threadIdx.x;
  if (d >= D) return;
  const int n = min(64, S - b * 64);
  const long long off = (long long)h * S * D;
  float sum = 0.f;
  for (int j = 0; j < n; ++j) {
    sum += __bfloat162float(k[off + (long long)(b * 64 + j) * D + d]);
  }
  mean[((long long)h * ((S + 63) / 64) + b) * D + d] = sum / n;
}

// R6 selector: eight logical lanes are four physical-block candidates, with
// two lanes computing the same block's D halves.  A causal partial final
// block means only through t.  Strict score order and descending block-id
// ties reproduce the public reference's descending (score, block) sort.
__global__ __launch_bounds__(8) void select_pair_kernel(
    const bf* q, const bf* k, const float* mean,
    int S, int D, int H, Mask2* masks) {
  const int lane = threadIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.x;
  const int half = lane & 1;
  const int block_lane = lane >> 1;
  const long long off = ((long long)blockIdx.z * H + h) * S * D;
  const long long mio =
      ((long long)blockIdx.z * H + h) * ((S + 63) / 64) * D;
  __shared__ float xq[128];
  __shared__ float scores[128];
  for (int d = lane; d < D; d += 8) {
    xq[d] = __bfloat162float(q[off + (long long)t * D + d]);
  }
  __syncwarp();
  const int nb = t / 64 + 1;
  for (int group = 0; group < nb; group += 4) {
    const int b = group + block_lane;
    const int begin_d = half * (D / 2);
    const int end_d = begin_d + D / 2;
    float part = 0.f;
    if (b < nb) {
      if (b < nb - 1) {
        for (int d = begin_d; d < end_d; ++d) {
          part = fmaf(xq[d], mean[mio + (long long)b * D + d], part);
        }
      } else {
        for (int j = b * 64; j <= t; ++j) {
          for (int d = begin_d; d < end_d; ++d) {
            part = fmaf(
                xq[d], __bfloat162float(k[off + (long long)j * D + d]), part);
          }
        }
        part /= t - b * 64 + 1;
      }
    }
    const float merged = part + __shfl_down_sync(0xff, part, 1);
    if (half == 0 && b < nb) scores[b] = merged * rsqrtf((float)D);
  }
  __syncwarp();
  if (lane == 0) {
    int best[8];
#pragma unroll
    for (int z = 0; z < 8; ++z) best[z] = -1;
    for (int b = 0; b < nb; ++b) {
      for (int z = 0; z < 8; ++z) {
        if (best[z] < 0 || scores[b] > scores[best[z]] ||
            (scores[b] == scores[best[z]] && b > best[z])) {
          for (int y = 7; y > z; --y) best[y] = best[y - 1];
          best[z] = b;
          break;
        }
      }
    }
    Mask2 selected = {0ull, 0ull};
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int b = best[z];
      if (b < 0) continue;
      if (b < 64) selected.lo |= 1ull << b;
      else selected.hi |= 1ull << (b - 64);
    }
    masks[((long long)blockIdx.z * H + h) * S + t] = selected;
  }
}

template<int D>
__global__ __launch_bounds__(32) void attend_keyparallel_kernel(
    const bf* q, const bf* k, const bf* v, const Mask2* masks,
    bf* out, int S, int H) {
  constexpr int MAXK = 576;
  constexpr int D_HALF = D / 2;
  static_assert(MAXK == 9 * 64, "eight selected banks plus one local bank");
  static_assert(D == 64 || D == 128, "template instantiation supports D 64/128");
  const int lane = threadIdx.x;
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const long long off = ((long long)blockIdx.z * H + h) * S * D;

  // ids is signed so all initialization stores visibly precede the warp
  // barrier. Additional storage is 576*(4+4)+D*4+8 bytes (4,872 / 5,128).
  __shared__ int ids[MAXK];
  __shared__ float scores[MAXK];
  __shared__ float qmem[D];
  for (int slot = lane; slot < MAXK; slot += 32) ids[slot] = -1;
#pragma unroll
  for (int d = lane; d < D; d += 32) {
    qmem[d] = __bfloat162float(q[off + (long long)t * D + d]);
  }
  __syncwarp(0xffffffff);

  float qv[D_HALF];
#pragma unroll
  for (int d = 0; d < D_HALF; ++d) {
    // Even lanes hold the lower D/2; odd lanes hold the upper D/2.
    qv[d] = qmem[(lane & 1) * D_HALF + d];
  }
  const Mask2 chosen = masks[((long long)blockIdx.z * H + h) * S + t];

  // b numbers physical 64-key blocks.  selected means precisely a chosen
  // mask bit; a nonselected block can contribute only the current local
  // suffix.  An earlier nonselected local block is wholly covered by the
  // selected current block, so the full-block shortcut does not lose keys.
  for (int b = 0; b <= t / 64; ++b) {
    const bool selected = b < 64
        ? ((chosen.lo >> b) & 1ull) != 0ull
        : ((chosen.hi >> (b - 64)) & 1ull) != 0ull;
    if (!selected && b * 64 + 63 < t - 63) continue;
    const int begin = b * 64;
    const int finish = min(b * 64 + 64, t + 1);
    const int base = b < 64
        ? __popcll(chosen.lo & ((1ull << min(b, 63)) - 1ull))
        : __popcll(chosen.lo) +
          __popcll(chosen.hi & ((1ull << (b - 64)) - 1ull));

    // ALL lanes execute every group and every shuffle, even when their own
    // key is inactive.  lane>>1 is the only within-group key identifier.
    for (int group = begin; group < finish; group += 16) {
      const int j = group + (lane >> 1);
      const bool causal_key = j < t + 1;
      const bool active =
          causal_key && j < finish && (selected || (j > t - 64 && !selected));
      const int key_offset = (lane & 1) * D_HALF;
      float part = 0.f;
      if (active) {
        const long long key_base = off + (long long)j * D;
#pragma unroll
        for (int d = 0; d < D_HALF; ++d) {
          part = fmaf(qv[d],
              __bfloat162float(k[key_base + key_offset + d]), part);
        }
      }
      const float merged = part + __shfl_down_sync(0xffffffff, part, 1);
      if ((lane & 1) == 0 && active) {
        // In a selected block base is fixed for every group.  In a local-only
        // block no selected bit is added and unused prefix slots stay -1.
        const int slot = base * 64 + (j - begin);
        if (slot >= 0 && slot < MAXK) {
          scores[slot] = merged * rsqrtf((float)D);
          ids[slot] = j;
        }
      }
    }
  }

  // This barrier makes all scores jointly visible and enforces write order
  // before every later validity read, even for a key written by lane zero.
  __syncwarp(0xffffffff);
  __shared__ float max_shared;
  __shared__ float denom_shared;
  if (lane == 0) {
    const int used = 9 * 64;
    float max_score = -INFINITY;
    for (int slot = 0; slot < used; ++slot) {
      const int physical_id = ids[slot];
      if (physical_id >= 0) {
        max_score = fmaxf(max_score, scores[slot]);
      }
    }
    float denom = 0.f;
    for (int slot = 0; slot < used; ++slot) {
      if (ids[slot] >= 0) denom += expf(scores[slot] - max_score);
    }
    max_shared = max_score;
    denom_shared = denom;
  }
  __syncwarp(0xffffffff);

  float acc[D / 32];
#pragma unroll
  for (int r = 0; r < D / 32; ++r) acc[r] = 0.f;
  for (int slot = 0; slot < MAXK; ++slot) {
    const int physical_id = ids[slot];
    if (physical_id >= 0) {
      const float weight = expf(scores[slot] - max_shared) / denom_shared;
#pragma unroll
      for (int r = 0; r < D / 32; ++r) {
        const int own_d = r * 32 + lane;
        acc[r] = fmaf(weight,
            __bfloat162float(v[off + (long long)physical_id * D + own_d]), acc[r]);
      }
    }
  }
  // Correct per-dimension accumulator ownership independent of key-pair IDs.
#pragma unroll
  for (int r = 0; r < D / 32; ++r) {
    const int own_d = r * 32 + lane;
    out[off + (long long)t * D + own_d] = __float2bfloat16(acc[r]);
  }
}

torch::Tensor nsa(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
  TORCH_CHECK(q.dim() == 4, "q must have shape B,H,S,D");
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == at::kBFloat16,
              "q must be contiguous CUDA BF16");
  TORCH_CHECK(k.is_cuda() && k.is_contiguous() && k.scalar_type() == at::kBFloat16,
              "k must be contiguous CUDA BF16");
  TORCH_CHECK(v.is_cuda() && v.is_contiguous() && v.scalar_type() == at::kBFloat16,
              "v must be contiguous CUDA BF16");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(),
              "q, k and v must have the same B,H,S,D shape");
  const long long B_ll = (long long)q.size(0);
  const long long H_ll = (long long)q.size(1);
  const long long S_ll = (long long)q.size(2);
  const long long D_ll = (long long)q.size(3);
  TORCH_CHECK(B_ll <= 65535 && H_ll <= 65535 && S_ll <= 65535,
              "B, H and S must not exceed the CUDA y/z grid limit");
  TORCH_CHECK(B_ll + H_ll + S_ll + D_ll <= 2147483647,
              "shape descriptor exceeds host integer capacity");
  const int B = (int)B_ll;
  const int H = (int)H_ll;
  const int S = (int)S_ll;
  const int D = (int)D_ll;
  TORCH_CHECK(B > 0 && H > 0 && S > 0, "B, H and S must be positive");
  TORCH_CHECK(D == 64 || D == 128, "D must be 64 or 128");
  TORCH_CHECK(S <= 8192, "S must not exceed 8192");
  const int nb = (S + 63) / 64;
  auto out = torch::empty_like(q);
  auto mean = torch::empty({B, H, nb, D}, q.options().dtype(at::kFloat));
  auto masks = torch::empty({B, H, S, 2}, q.options().dtype(at::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 mean_grid(nb, H, B);
  const dim3 select_grid(S, H, B);
  const dim3 attend_grid(H, S, B);
  mean_kernel<<<mean_grid, D, 0, stream>>>(
      (const bf*)k.data_ptr(), mean.data_ptr<float>(), S, D, H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  select_pair_kernel<<<select_grid, 8, 0, stream>>>(
      (const bf*)q.data_ptr(), (const bf*)k.data_ptr(),
      mean.data_ptr<float>(), S, D, H, (Mask2*)masks.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (D == 64) {
    attend_keyparallel_kernel<64><<<attend_grid, 32, 0, stream>>>(
        (const bf*)q.data_ptr(), (const bf*)k.data_ptr(),
        (const bf*)v.data_ptr(), (const Mask2*)masks.data_ptr(),
        (bf*)out.data_ptr(), S, H);
  } else {
    attend_keyparallel_kernel<128><<<attend_grid, 32, 0, stream>>>(
        (const bf*)q.data_ptr(), (const bf*)k.data_ptr(),
        (const bf*)v.data_ptr(), (const Mask2*)masks.data_ptr(),
        (bf*)out.data_ptr(), S, H);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("nsa", &nsa); }
"""

CUDA_SOURCE = SOURCE


# No Python ast for C++; nvcc validates the actual extension kernel.

# Import builds the module through PyTorch's standard CUDA extension path.  No
# input is fabricated and no CUDA call is made by Model construction itself.
KEY = hashlib.sha256(CUDA_SOURCE.encode("utf-8")).hexdigest()[:16]
BUILD = Path(os.getenv(
    "NSA_BUILD_DIR", str(Path.home() / ".cache" / "nsa_rsi"))) / KEY
BUILD.mkdir(parents=True, exist_ok=True)

from torch.utils.cpp_extension import load_inline

ext_module = load_inline(
    name="n" + KEY,
    cpp_sources="",
    cuda_sources=CUDA_SOURCE,
    build_directory=str(BUILD),
    extra_cuda_cflags=[
        "-O3", "-std=c++17", "--use_fast_math",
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
        return ext_module.nsa(q, k, v)

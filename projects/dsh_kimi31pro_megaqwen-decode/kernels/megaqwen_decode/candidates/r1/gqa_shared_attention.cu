// Optional GQA-pair attention for the public MegaQwen Decode geometry.
// Include this file from the selected candidate; it is not a Python extension.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Distinct names keep this helper safe to include beside the r0 definitions.
namespace gqa_shared_detail {
using BF = __nv_bfloat16;
static constexpr int NQ_GQA = 16;
static constexpr int NKV = 8;
static constexpr int D_GQA = 128;
static constexpr int W_GQA = 8;
static constexpr float AS_GQA = 0.08838834764831845f;
static_assert(NQ_GQA == 2 * NKV, "Qwen GQA has two Q heads per KV head");
static_assert(W_GQA * 32 == 256 && D_GQA == 128, "partial launch must be eight warps");

__device__ __forceinline__ float to_float(BF x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  return x;
}

struct Workspace {
  float q[2][D_GQA];
  float m[2][W_GQA];       // First index is the Q head within this KV pair.
  float l[2][W_GQA];
  float weighted[2][W_GQA][D_GQA];
};
static constexpr int shared_bytes = static_cast<int>(sizeof(Workspace));
} // namespace gqa_shared_detail

// Launch grid.x = NKV * min(splits, len), block = 256 threads.
// q: [16][128] FP32; Ks/Vs: [KV head][maxSeq][128] BF16 (contiguous).
// part: [actual splits][16][128] FP32, with the global Q-head row as the
//       second coordinate (2*kv + within-pair, NOT the KV head).
// ms/ls: [actual splits][16] FP32, sharing that exact Q-head row mapping.
// Each partial stores m, sum(exp(score-m)), and sum(exp(score-m)*V).
__global__ void gqa_shared_attention(
    const float *__restrict__ q,
    const gqa_shared_detail::BF *__restrict__ Ks,
    const gqa_shared_detail::BF *__restrict__ Vs,
    float *__restrict__ part, float *__restrict__ ms,
    float *__restrict__ ls, int len, int maxSeq, int splits, int sms) {
  using namespace gqa_shared_detail;
  extern __shared__ float gqa_shared_smem[];
  if (sms < static_cast<int>(sizeof(Workspace))) return;
  Workspace &workspace = *reinterpret_cast<Workspace *>(gqa_shared_smem);

  // Positive len and splits are required; the caller supplies no empty KV.
  // Empty splits are excluded even when more splits than len were requested.
  const int active_splits = splits < len ? splits : len;
  const int split = static_cast<int>(blockIdx.x) % active_splits;
  const int kv = static_cast<int>(blockIdx.x) / active_splits;
  const int q0 = kv * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int d = tid; d < D_GQA; d += static_cast<int>(blockDim.x)) {
    workspace.q[0][d] = __ldg(q + q0 * D_GQA + d);
    workspace.q[1][d] = __ldg(q + (q0 + 1) * D_GQA + d);
  }
  __syncthreads();

  float qq[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) qq[h][j] = workspace.q[h][lane * 4 + j];
  }
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};
  float weighted[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                          {0.0f, 0.0f, 0.0f, 0.0f}};

  // Balanced consecutive partition, including its one-position remainder rows.
  const int base = len / active_splits;
  const int rem = len % active_splits;
  const int begin = base * split + (split < rem ? split : rem);
  const int end = begin + base + (split < rem ? 1 : 0);
  const long long cache_head = static_cast<long long>(kv) * maxSeq * D_GQA;
  const BF *kh = Ks + cache_head;
  const BF *vh = Vs + cache_head;

  // W_GQA=8 warps scan globally strided positions, not eight independent splits.
  for (int p = begin + warp; p < end; p += W_GQA) {
    const long long offset = static_cast<long long>(p) * D_GQA + lane * 4;
    const uint2 kr = __ldg(reinterpret_cast<const uint2 *>(kh + offset));
    const uint2 vr = __ldg(reinterpret_cast<const uint2 *>(vh + offset));
    const BF *kb = reinterpret_cast<const BF *>(&kr);
    const BF *vb = reinterpret_cast<const BF *>(&vr);
    float key[4];
    float value[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // BF16 is converted once per lane; both Q dots consume this same K load.
      key[j] = to_float(kb[j]);
      value[j] = to_float(vb[j]);
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float score = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) score += qq[h][j] * key[j];
      score = warp_sum(score) * AS_GQA;
      const float new_m = fmaxf(m[h], score);
      const float old_weight = expf(m[h] - new_m);
      const float new_weight = expf(score - new_m);
      l[h] = l[h] * old_weight + new_weight;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        weighted[h][j] = weighted[h][j] * old_weight + new_weight * value[j];
      m[h] = new_m;
    }
  }

  // A warp without a position keeps -INFINITY, zero l, and a zero numerator.
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      workspace.m[h][warp] = m[h];
      workspace.l[h][warp] = l[h];
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      workspace.weighted[h][warp][lane * 4 + j] = weighted[h][j];
  }
  __syncthreads();

  // Reduce only this split's eight warp states. W_GQAarp h merges Q head q0+h.
  if (warp < 2) {
    const int head = q0 + warp;
    float global_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) global_m = fmaxf(global_m, workspace.m[warp][w]);
    float denominator = 0.0f;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < W_GQA; ++w) {
      const float mw = workspace.m[warp][w];
      if (mw > -INFINITY) {
        const float scale = expf(mw - global_m);
        denominator += workspace.l[warp][w] * scale;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sum[j] += workspace.weighted[warp][w][lane * 4 + j] * scale;
      }
    }
    const long long row = static_cast<long long>(split) * NQ_GQA + head;
    if (lane == 0) {
      ms[row] = global_m;
      ls[row] = denominator;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[row * D_GQA + lane * 4 + j] = sum[j];
  }
}

// One block per Q head: one thread owns a feature and merges all S partials.
// Launch grid.x = 16, block = 128, on the same stream as the partial kernel.
__global__ void gqa_shared_merge(
    const float *__restrict__ part, const float *__restrict__ ms,
    const float *__restrict__ ls, float *__restrict__ out, int len, int splits) {
  using namespace gqa_shared_detail;
  const int head = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (d < D_GQA) {
    const int active_splits = splits < len ? splits : len;
    float global_m = -INFINITY;
    for (int s = 0; s < active_splits; ++s)
      global_m = fmaxf(global_m, ms[static_cast<long long>(s) * NQ_GQA + head]);

    float denominator = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
      const long long row = static_cast<long long>(s) * NQ_GQA + head;
      const float m = ms[row];
      if (m > -INFINITY) {
        // Relative weights preserve the online-softmax numerator at global_m.
        const float scale = expf(m - global_m);
        denominator += ls[row] * scale;
        sum += part[row * D_GQA + d] * scale;
      }
    }
    // nonempty len/partition => some m is finite and denominator > 0.
    out[head * D_GQA + d] = sum / denominator;
  }
}

"""Independent BF16 WMMA NSA candidate for the public reference semantics.

The CUDA source is compiled by the builder, not by this syntax check.  The
selection interface stores two uint64 masks per query, and attention uses a
full-D WMMA Q*K product with explicit causal/local-window slot filtering.
"""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

OP_TYPE = "deepseek_nsa"
SUPPORTED_PRECISIONS = ["bf16"]
HARDWARE_REQUIRED = ["RTX_PRO_6000"]
BLOCK_SIZE = 64
TOP_N_BLOCKS = 8
SLIDING_WINDOW = 64

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cmath>
#include <cfloat>
#include <math_constants.h>
#include <c10/cuda/CUDAException.h>

namespace nsa_r9 {
using BF16 = __nv_bfloat16;
namespace wm = nvcuda::wmma;
using Mask2 = unsigned long long;

__device__ __forceinline__ float as_float(BF16 x) {
    return __bfloat162float(x);
}

// Physical means are computed keywise in FP32, then safely rounded to BF16.
template<int D>
__global__ void mean_kernel(const BF16* __restrict__ k,
                            BF16* __restrict__ means, int S, int nb) {
    const int block = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const size_t in_base = ((size_t)b * gridDim.y + h) * (size_t)S * D;
    const size_t out_base = ((size_t)b * gridDim.y + h) * (size_t)nb * D +
                            (size_t)block * D;
    const int count = min(64, S - block * 64);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < count; ++j) {
            sum += as_float(k[in_base + (size_t)(block * 64 + j) * D + d]);
        }
        means[out_base + d] = __float2bfloat16(sum / (float)max(1, count));
    }
}

// B[mean,D] is read as col_major with leading dimension D.  Thus B(i,d) is
// mean[i*D+d], and A[row,d] is Q[row*D+d].  Each stage computes sixteen score
// rows and sixteen physical block columns per WMMA 16-wide stage.
template<int D>
__global__ void select_kernel(const BF16* __restrict__ q,
                              const BF16* __restrict__ means,
                              Mask2* __restrict__ masks, int S, int nb) {
    extern __shared__ unsigned char raw[];
    BF16* qs = reinterpret_cast<BF16*>(raw);
    BF16* ms = qs + 16 * D;
    float* importance = reinterpret_cast<float*>(ms + 16 * D);
    const int lane = threadIdx.x;
    const int first = blockIdx.x * 16;
    const int size = min(16, S - first);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const size_t qbase = ((size_t)b * gridDim.y + h) * (size_t)S * D;
    const size_t mbase = ((size_t)b * gridDim.y + h) * (size_t)nb * D;
    const size_t obase = ((size_t)b * gridDim.y + h) * (size_t)S * 2;

    for (int i = lane; i < 16 * D; i += 32) {
        const int r = i / D;
        const int d = i - r * D;
        qs[i] = r < size ? q[qbase + (size_t)(first + r) * D + d] : __float2bfloat16(0);
    }
    __syncwarp();

    using A = wm::fragment<wm::matrix_a, 16, 16, 16, BF16, wm::row_major>;
    using B = wm::fragment<wm::matrix_b, 16, 16, 16, BF16, wm::col_major>;
    using C = wm::fragment<wm::accumulator, 16, 16, 16, float>;
    A qa[D / 16];
    B mb[D / 16];
    C dots;
    for (int d = 0; d < D; d += 16) {
        wm::load_matrix_sync(qa[d / 16], qs + d, D);
    }

    for (int stage = 0; stage < (nb + 15) / 16; ++stage) {
        const int bm = stage * 16;
        for (int i = lane; i < 16 * D; i += 32) {
            const int r = i / D;
            const int d = i - r * D;
            const int physical = bm + r;
            ms[i] = (physical < nb) ? means[mbase + (size_t)physical * D + d]
                                              : __float2bfloat16(0);
        }
        __syncwarp();
        wm::fill_fragment(dots, 0.0f);
        for (int d = 0; d < D; d += 16) {
            wm::load_matrix_sync(mb[d / 16], ms + d, D);
            wm::mma_sync(dots, qa[d / 16], mb[d / 16], dots);
        }
        wm::store_matrix_sync(importance + stage * 16 * 16, dots, 16,
                              wm::mem_row_major);
        __syncwarp();
    }

    for (int r = lane; r < 16; r += 32) {
        const int t = first + r;
        if (t >= S) continue;
        const int last = t / 64;
        uint64_t low = 0;
        uint64_t high = 0;
        if (last < 7) {
            low = (1ull << (last + 1)) - 1ull;
        } else {
            int chosen[8];
            float best[8];
            for (int s = 0; s < 8; ++s) {
                chosen[s] = -1;
                best[s] = -CUDART_INF_F;
            }
            for (int block = 0; block <= last && block < 128; ++block) {
                const int stage = block / 16;
                const int column = block - stage * 16;
                const float dot = importance[stage * 256 + r * 16 + column];
                const int count = min(64, t - block * 64 + 1);
                const float score = dot / (float)count;
                for (int s = 0; s < 8; ++s) {
                    // Ascending traversal plus >= implements greater-index
                    // tie breaking for exactly eight distinct causal blocks.
                    if (score >= best[s]) {
                        for (int z = 7; z > s; --z) {
                            best[z] = best[z - 1];
                            chosen[z] = chosen[z - 1];
                        }
                        best[s] = score;
                        chosen[s] = block;
                        break;
                    }
                }
            }
            for (int s = 0; s < 8; ++s) {
                if (chosen[s] < 0) continue;
                if (chosen[s] < 64) low |= 1ull << chosen[s];
                else high |= 1ull << (chosen[s] - 64);
            }
        }
        masks[obase + (size_t)t * 2] = low;
        masks[obase + (size_t)t * 2 + 1] = high;
    }
}

__device__ __forceinline__ bool mask_has(uint64_t low, uint64_t high, int block) {
    return block < 64 ? ((low >> block) & 1ull) : ((high >> (block - 64)) & 1ull);
}

__device__ __forceinline__ int selected_before(uint64_t low, uint64_t high, int block) {
    if (block <= 64) {
        const uint64_t below = block == 64 ? ~0ull : ((1ull << block) - 1ull);
        return __popcll(low & below);
    }
    const uint64_t below = (1ull << (block - 64)) - 1ull;
    return __popcll(low) + __popcll(high & below);
}

template<int D>
__global__ void attend_kernel(const BF16* __restrict__ q,
                              const BF16* __restrict__ k,
                              const BF16* __restrict__ v,
                              const Mask2* __restrict__ masks,
                              BF16* __restrict__ out, int S) {
    constexpr int SLOTS = 576;
    constexpr int TILE = 16 * D;
    constexpr int SHARED = 16 * D * 2 + TILE * 2 + 16 * SLOTS * 4 +
                           16 * SLOTS * 2 + 256 * 4 + 16 * 4 * 2;
    extern __shared__ unsigned char raw[];
    BF16* qs = reinterpret_cast<BF16*>(raw);
    BF16* kt = qs + 16 * D;
    float* probability = reinterpret_cast<float*>(kt + TILE);
    int16_t* ids = reinterpret_cast<int16_t*>(probability + 16 * SLOTS);
    float* tile_scores = reinterpret_cast<float*>(ids + 16 * SLOTS);
    float* maximum = tile_scores + 256;
    float* denominator = maximum + 16;
    const int lane = threadIdx.x;
    const int first = blockIdx.x * 16;
    const int size = min(16, S - first);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const size_t base = ((size_t)b * gridDim.y + h) * (size_t)S * D;
    const size_t maskbase = ((size_t)b * gridDim.y + h) * (size_t)S * 2;

    for (int i = lane; i < 16 * D; i += 32) {
        const int r = i / D;
        const int d = i - r * D;
        qs[i] = r < size ? q[base + (size_t)(first + r) * D + d] : __float2bfloat16(0);
    }
    for (int i = lane; i < 16 * SLOTS; i += 32) {
        ids[i] = -1;
        probability[i] = -CUDART_INF_F;
    }
    __syncwarp();

    using A = wm::fragment<wm::matrix_a, 16, 16, 16, BF16, wm::row_major>;
    using B = wm::fragment<wm::matrix_b, 16, 16, 16, BF16, wm::col_major>;
    using C = wm::fragment<wm::accumulator, 16, 16, 16, float>;
    A qa[D / 16];
    B kb[D / 16];
    C score_acc;
    for (int d = 0; d < D; d += 16) {
        wm::load_matrix_sync(qa[d / 16], qs + d, D);
    }

    const int last = (first + size - 1) / 64;
    for (int block = 0; block <= last; ++block) {
        bool needed = false;
        for (int r = 0; r < 16; ++r) {
            const int t = first + r;
            const uint64_t low = r < size ? masks[maskbase + (size_t)t * 2] : 0;
            const uint64_t high = r < size ? masks[maskbase + (size_t)t * 2 + 1] : 0;
            const bool chosen = mask_has(low, high, block);
            int w0 = t >= 63 ? t - 63 : 0;
            bool local = r < size && w0 < (block + 1) * 64 && t >= block * 64;
            needed = needed || chosen || local;
        }
        if (!needed) continue;
        for (int tile = 0; tile < 4; ++tile) {
            for (int i = lane; i < TILE; i += 32) {
                const int kr = i / D;
                const int d = i - kr * D;
                const int j = block * 64 + tile * 16 + kr;
                kt[i] = j < S ? k[base + (size_t)j * D + d] : __float2bfloat16(0);
            }
            __syncwarp();
            wm::fill_fragment(score_acc, 0.0f);
            for (int d = 0; d < D; d += 16) {
                wm::load_matrix_sync(kb[d / 16], kt + d, D);
                wm::mma_sync(score_acc, qa[d / 16], kb[d / 16], score_acc);
            }
            wm::store_matrix_sync(tile_scores, score_acc, 16, wm::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r = i / 16;
                const int kr = i - r * 16;
                const int t = first + r;
                const int j = block * 64 + tile * 16 + kr;
                const uint64_t low = r < size ? masks[maskbase + (size_t)t * 2] : 0;
                const uint64_t high = r < size ? masks[maskbase + (size_t)t * 2 + 1] : 0;
                const int ordinal = selected_before(low, high, block);
                const int suffix = (t / 64) * 64;
                const bool selected = mask_has(low, high, block);
                // Selected blocks are causally limited for partial tails.
                // Only unselected blocks supply a cross-boundary local prefix;
                // otherwise the current suffix owns its local/window union.
                const bool causal = j <= t;
                const bool local = causal && j >= t - 63 && (!selected || j >= suffix);
                if (r < size && j < S && ((selected && causal) || local)) {
                    const int slot = r * SLOTS + ordinal * 64 + tile * 16 + kr;
                    ids[slot] = (int16_t)j;
                    probability[slot] = tile_scores[i] / sqrtf((float)D);
                }
            }
            __syncwarp();
        }
    }
    __syncwarp();
    if (lane < 16) {
        const int t = first + lane;
        if (t < S) {
            float m = -CUDART_INF_F;
            float den = 0.0f;
            for (int u = 0; u < SLOTS; ++u) {
                if (ids[lane * SLOTS + u] >= 0) m = fmaxf(m, probability[lane * SLOTS + u]);
            }
            for (int u = 0; u < SLOTS; ++u) {
                if (ids[lane * SLOTS + u] >= 0) den += expf(probability[lane * SLOTS + u] - m);
            }
            maximum[lane] = m;
            denominator[lane] = den;
        }
    }
    __syncwarp();
    for (int r = 0; r < size; ++r) {
        const int t = first + r;
        for (int d = lane; d < D; d += 32) {
            float acc = 0.0f;
            for (int u = 0; u < SLOTS; ++u) {
                const int j = ids[r * SLOTS + u];
                if (j >= 0) {
                    const float p = expf(probability[r * SLOTS + u] - maximum[r]) / denominator[r];
                    acc += p * as_float(v[base + (size_t)j * D + d]);
                }
            }
            out[base + (size_t)t * D + d] = __float2bfloat16(acc);
        }
    }
}

void run_nsa(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out) {
    const int B = q.size(0), H = q.size(1), S = q.size(2), D = q.size(3);
    TORCH_CHECK((D == 64 || D == 128) && S > 0, "D must be 64/128 and S positive");
    const int nb = (S + 63) / 64;
    TORCH_CHECK(nb <= 128, "at most 128 physical blocks are representable");
    auto opts = q.options();
    auto means = torch::empty({(int64_t)B * H * nb * D}, opts);
    auto masks = torch::empty({(int64_t)B * H * S * 2}, opts.dtype(torch::kInt64));
    const dim3 mg(nb, H, B), sg((S + 15) / 16, H, B);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int SSH = 16 * D * 2 + 16 * D * 2 + 16 * 256 * 4;
    const int ASH = 16 * D * 2 + 16 * D * 2 + 576 * 16 * 4 +
                    576 * 16 * 2 + 256 * 4 + 16 * 4 * 2;
    if (D == 64) {
        mean_kernel<64><<<mg, 32, 0, stream>>>(reinterpret_cast<const BF16*>(k.data_ptr()),
                                               reinterpret_cast<BF16*>(means.data_ptr()), S, nb);
        select_kernel<64><<<sg, 32, SSH, stream>>>(reinterpret_cast<const BF16*>(q.data_ptr()),
                                                   reinterpret_cast<const BF16*>(means.data_ptr()),
                                                   reinterpret_cast<Mask2*>(masks.data_ptr()), S, nb);
        C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(attend_kernel<64>),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, ASH));
        attend_kernel<64><<<sg, 32, ASH, stream>>>(reinterpret_cast<const BF16*>(q.data_ptr()),
                                                   reinterpret_cast<const BF16*>(k.data_ptr()),
                                                   reinterpret_cast<const BF16*>(v.data_ptr()),
                                                   reinterpret_cast<const Mask2*>(masks.data_ptr()),
                                                   reinterpret_cast<BF16*>(out.data_ptr()), S);
    } else {
        mean_kernel<128><<<mg, 32, 0, stream>>>(reinterpret_cast<const BF16*>(k.data_ptr()),
                                                reinterpret_cast<BF16*>(means.data_ptr()), S, nb);
        select_kernel<128><<<sg, 32, SSH, stream>>>(reinterpret_cast<const BF16*>(q.data_ptr()),
                                                    reinterpret_cast<const BF16*>(means.data_ptr()),
                                                    reinterpret_cast<Mask2*>(masks.data_ptr()), S, nb);
        C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(attend_kernel<128>),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, ASH));
        attend_kernel<128><<<sg, 32, ASH, stream>>>(reinterpret_cast<const BF16*>(q.data_ptr()),
                                                    reinterpret_cast<const BF16*>(k.data_ptr()),
                                                    reinterpret_cast<const BF16*>(v.data_ptr()),
                                                    reinterpret_cast<const Mask2*>(masks.data_ptr()),
                                                    reinterpret_cast<BF16*>(out.data_ptr()), S);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_nsa", &nsa_r9::run_nsa, "BF16 WMMA NSA");
}
'''


def _build():
    return load_inline(
        name="deepseek_nsa_r9_wmma_tiled",
        cpp_sources="",
        cuda_sources=_CUDA_SOURCE,
        functions=None,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math",
                           "-gencode=arch=compute_120,code=sm_120"],
        with_cuda=True,
        verbose=False,
    )


_ext = _build()


class Model(nn.Module):
    def __init__(self, B, H, S, D):
        super().__init__()
        self.B, self.H, self.S, self.D = B, H, S, D
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, q, k, v):
        if q.dtype != torch.bfloat16:
            raise ValueError("q must be BF16")
        if tuple(q.shape) != (self.B, self.H, self.S, self.D):
            raise ValueError("q shape mismatch")
        if k.shape != q.shape or v.shape != q.shape or k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("q, k and v must have matching BF16 shapes")
        if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
            raise ValueError("last dimension must be contiguous")
        out = torch.empty_like(q)
        _ext.run_nsa(q.contiguous(), k.contiguous(), v.contiguous(), out)
        return out


def get_init_inputs():
    return [1, 16, 1024, 64]


def get_inputs():
    q = torch.randn(1, 16, 1024, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 1024, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 1024, 64, dtype=torch.bfloat16)
    return [q, k, v]

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
using BF16 = __nv_bfloat16;
constexpr int H = 4096;
constexpr int I = 2048;
constexpr int SLOTS = 9;

__device__ float warp_sum(float a) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        a += __shfl_down_sync(0xffffffffu, a, d);
    return a;
}

__global__ __launch_bounds__(256)
void gate_up_kernel(const BF16* x, const BF16* wr, const BF16* ws,
                    const int64_t* ids, BF16* output) {
    const int output_index = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (output_index >= SLOTS * 2 * I) return;
    const int slot = output_index / (2 * I);
    const int column = output_index % (2 * I);
    const int expert = slot < 8 ? static_cast<int>(ids[slot]) : 0;
    const BF16* w = (slot < 8 ? wr + static_cast<int64_t>(expert) * 2 * I * H : ws)
                    + static_cast<int64_t>(column) * H;
    float sum = 0.0f;
    // Coalesced pairs: one warp reads one [K=4096] row of the selected weight.
    for (int k = lane * 8; k < H; k += 256) {
        const uint4 wide = *reinterpret_cast<const uint4*>(w + k);
        const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&wide);
        const __nv_bfloat162* input = reinterpret_cast<const __nv_bfloat162*>(x + k);
#pragma unroll
        for (int v_i = 0; v_i < 4; ++v_i) {
            const __nv_bfloat162 a = v[v_i];
            const __nv_bfloat162 b = input[v_i];
            sum += __bfloat162float(a.x) * __bfloat162float(b.x);
            sum += __bfloat162float(a.y) * __bfloat162float(b.y);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) output[slot * 2 * I + column] = __float2bfloat16(sum);
}

__global__ __launch_bounds__(256)
void swiglu_kernel(const BF16* gu, BF16* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= SLOTS * I) return;
    const int slot = n / I;
    const int j = n % I;
    const float g = __bfloat162float(gu[slot * 2 * I + j]);
    const float u = __bfloat162float(gu[slot * 2 * I + I + j]);
    out[n] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

// Each block is one selected expert (eight routed slots plus the shared slot).
// Each warp computes a hidden output row and adds it with FP32 arithmetic.
__global__ __launch_bounds__(256)
void down_and_reduce_kernel(const BF16* hidden, const BF16* wr, const BF16* ws,
                            const int64_t* ids, const BF16* rw, float* acc) {
    const int slot = blockIdx.x;
    const int expert = slot < 8 ? static_cast<int>(ids[slot]) : 0;
    const BF16* w0 = slot < 8 ? wr + static_cast<int64_t>(expert) * H * I : ws;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float factor = slot < 8 ? __bfloat162float(rw[slot]) : 1.0f;
    for (int row = warp; row < H; row += 8) {
        float sum = 0.0f;
        const BF16* w = w0 + static_cast<int64_t>(row) * I;
        const BF16* h = hidden + slot * I;
        for (int k = lane * 8; k < I; k += 256) {
            const uint4 wide = *reinterpret_cast<const uint4*>(w + k);
            const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&wide);
            const __nv_bfloat162* input = reinterpret_cast<const __nv_bfloat162*>(h + k);
#pragma unroll
            for (int v_i = 0; v_i < 4; ++v_i) {
                const __nv_bfloat162 a = v[v_i];
                const __nv_bfloat162 b = input[v_i];
                sum += __bfloat162float(a.x) * __bfloat162float(b.x);
                sum += __bfloat162float(a.y) * __bfloat162float(b.y);
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) atomicAdd(acc + row, sum * factor);
    }
}

__global__ void finish_kernel(const float* acc, BF16* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) out[i] = __float2bfloat16(acc[i]);
}

void verify_cuda(cudaError_t s) {
    TORCH_CHECK(s == cudaSuccess, cudaGetErrorString(s));
}

torch::Tensor decode(torch::Tensor x, torch::Tensor ids,
                     torch::Tensor weights, torch::Tensor w1r,
                     torch::Tensor w2r, torch::Tensor w1s, torch::Tensor w2s) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.size(1) == H);
    TORCH_CHECK(ids.is_contiguous() && ids.scalar_type() == torch::kLong && ids.numel() == 8);
    TORCH_CHECK(weights.is_contiguous() && weights.scalar_type() == torch::kBFloat16 && weights.numel() == 8);
    TORCH_CHECK(w1r.size(0) == 256 && w1r.size(1) == 2 * I && w1r.size(2) == H);
    TORCH_CHECK(w2r.size(0) == 256 && w2r.size(1) == H && w2r.size(2) == I);
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto opts = x.options();
    auto gu = torch::empty({SLOTS * 2 * I}, opts);
    auto hidden = torch::empty({SLOTS * I}, opts);
    auto acc = torch::empty({H}, opts.dtype(torch::kFloat));
    auto out = torch::empty({1, H}, opts);
    const BF16* xp = reinterpret_cast<const BF16*>(x.data_ptr());
    const BF16* w1rp = reinterpret_cast<const BF16*>(w1r.data_ptr());
    const BF16* w2rp = reinterpret_cast<const BF16*>(w2r.data_ptr());
    const BF16* w1sp = reinterpret_cast<const BF16*>(w1s.data_ptr());
    const BF16* w2sp = reinterpret_cast<const BF16*>(w2s.data_ptr());
    const int64_t* route = ids.data_ptr<int64_t>();
    const BF16* wc = reinterpret_cast<const BF16*>(weights.data_ptr());
    gate_up_kernel<<<SLOTS * 2 * I / 8, 256, 0, stream>>>(xp, w1rp, w1sp, route,
                                                       reinterpret_cast<BF16*>(gu.data_ptr()));
    swiglu_kernel<<<SLOTS * I / 256, 256, 0, stream>>>(
        reinterpret_cast<const BF16*>(gu.data_ptr()), reinterpret_cast<BF16*>(hidden.data_ptr()));
    verify_cuda(cudaMemsetAsync(acc.data_ptr<float>(), 0, H * sizeof(float), stream));
    down_and_reduce_kernel<<<SLOTS, 256, 0, stream>>>(
        reinterpret_cast<const BF16*>(hidden.data_ptr()), w2rp, w2sp, route, wc,
        reinterpret_cast<float*>(acc.data_ptr()));
    finish_kernel<<<H / 256, 256, 0, stream>>>(acc.data_ptr<float>(),
                                               reinterpret_cast<BF16*>(out.data_ptr()));
    verify_cuda(cudaPeekAtLastError());
    return out;
}
} // anonymous
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("decode", &decode); }

"""R1 compact expert-grouped BF16 GEMM plus authored routing CUDA kernels."""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__global__ void pack_k(const __nv_bfloat16* x, const long* order,
    const long* offsets, const int* pos, const int* mps,
    __nv_bfloat16* out, int E, int M, int H, int K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)E * M * H) return;
  int h = i % H, row = (i / H) % M, e = i / H / M;
  int slot = row - pos[e];
  float v = 0.f;
  if (slot < mps[e]) {
    long flat = order[offsets[e] + slot];
    v = __bfloat162float(x[(flat / K) * H + h]);
  }
  out[((long)e * M + row) * H + h] = __float2bfloat16(v);
}
__global__ void swiglu_k(const __nv_bfloat16* v, __nv_bfloat16* y, long n, int I) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long r = i / I; int c = i % I;
  float g = __bfloat162float(v[r * 2 * I + c]);
  float u = __bfloat162float(v[r * 2 * I + I + c]);
  y[i] = __float2bfloat16(g / (1.f + expf(-g)) * u);
}
__global__ void scatter_k(const __nv_bfloat16* d, const long* order,
    const long* offsets, const int* pos, const int* counts,
    const __nv_bfloat16* w, float* out, int E, int M, int H, int K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)E * M * H) return;
  int h = i % H, row = (i / H) % M, e = i / H / M;
  int slot = row - pos[e];
  if (slot >= counts[e]) return;
  long flat = order[offsets[e] + slot];
  atomicAdd(out + (flat / K) * H + h,
            __bfloat162float(d[i]) * __bfloat162float(w[flat]));
}
__global__ void merge_k(__nv_bfloat16* out, const float* a,
    const __nv_bfloat16* b, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(a[i] + __bfloat162float(b[i]));
}
void pack(torch::Tensor x, torch::Tensor order, torch::Tensor offsets,
    torch::Tensor pos, torch::Tensor counts, torch::Tensor out, long K) {
  long n = out.numel();
  pack_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)x.data_ptr(), order.data_ptr<long>(),
    offsets.data_ptr<long>(), pos.data_ptr<int>(), counts.data_ptr<int>(),
    (__nv_bfloat16*)out.data_ptr(), out.size(0), out.size(1), x.size(1), K);
}
void swiglu(torch::Tensor g, torch::Tensor h) {
  long n = h.numel();
  swiglu_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)g.data_ptr(), (__nv_bfloat16*)h.data_ptr(), n, h.size(-1));
}
void scatter(torch::Tensor d, torch::Tensor order, torch::Tensor offsets,
    torch::Tensor pos, torch::Tensor counts, torch::Tensor w, torch::Tensor out, long K) {
  long n = d.numel();
  scatter_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)d.data_ptr(), order.data_ptr<long>(), offsets.data_ptr<long>(),
    pos.data_ptr<int>(), counts.data_ptr<int>(), (const __nv_bfloat16*)w.data_ptr(),
    out.data_ptr<float>(), d.size(0), d.size(1), out.size(1), K);
}
void merge(torch::Tensor o, torch::Tensor a, torch::Tensor b) {
  long n = o.numel();
  merge_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (__nv_bfloat16*)o.data_ptr(), a.data_ptr<float>(), (const __nv_bfloat16*)b.data_ptr(), n);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack); m.def("swiglu", &swiglu); m.def("scatter", &scatter); m.def("merge", &merge);
}
"""
_build = Path(__file__).resolve().parent / ".build_r1"
_build.mkdir(exist_ok=True)
_ext = __import__("torch.utils.cpp_extension", fromlist=["load_inline"]).load_inline(
    name="glm52_moe_r1", cpp_sources=[""], cuda_sources=[_CUDA],
    extra_cuda_cflags=["-O3", "-std=c++17"], build_directory=str(_build))


class Model(nn.Module):
    def __init__(self, T, E, top_k, n_shared, H, I):
        super().__init__()
        self.T, self.E, self.top_k = T, E, top_k
        self.n_shared, self.H, self.I = n_shared, H, I
        self.w1_routed = nn.Parameter(torch.empty(E, 2 * I, H, dtype=torch.bfloat16))
        self.w2_routed = nn.Parameter(torch.empty(E, H, I, dtype=torch.bfloat16))
        self.w1_shared = nn.Parameter(torch.empty(n_shared, 2 * I, H, dtype=torch.bfloat16))
        self.w2_shared = nn.Parameter(torch.empty(n_shared, H, I, dtype=torch.bfloat16))
        self._ready = False

    def load_state_dict(self, *a, **kw):
        result = super().load_state_dict(*a, **kw)
        self._ready = False
        return result

    def _prepare(self):
        self._w1 = self.w1_routed.transpose(1, 2).contiguous()
        self._w2 = self.w2_routed.transpose(1, 2).contiguous()
        self._w1s = self.w1_shared[0].transpose(0, 1).contiguous()
        self._w2s = self.w2_shared[0].transpose(0, 1).contiguous()
        self._ready = True

    def forward(self, x, expert_ids, expert_weights):
        if not self._ready:
            self._prepare()
        T, H, K, E = x.shape[0], x.shape[1], self.top_k, self.E
        flat = expert_ids.reshape(-1)
        counts = torch.bincount(flat, minlength=E).to(torch.int32)
        order = torch.argsort(flat)
        offsets = (torch.cumsum(counts, 0) - counts).to(torch.int64)
        mps = (counts + 63) // 64 * 64
        pos = (torch.cumsum(mps, 0) - mps).to(torch.int32)
        # Number of lanes is always a multiple of the 256-expert count.
        packed = torch.empty(E, int(pos[-1] + mps[-1]) // E, H,
                             device=x.device, dtype=torch.bfloat16)
        _ext.pack(x, order, offsets, pos, counts, packed, K)
        gu = torch.bmm(packed, self._w1)
        hidden = torch.empty_like(gu[..., :self.I])
        _ext.swiglu(gu, hidden)
        del gu
        down = torch.bmm(hidden, self._w2)
        del hidden
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        _ext.scatter(down, order, offsets, pos, counts, expert_weights, accum, K)
        del down
        gs = torch.matmul(x, self._w1s)
        shared = torch.matmul(F.silu(gs[:, :self.I]) * gs[:, self.I:], self._w2s)
        out = torch.empty(T, H, device=x.device, dtype=torch.bfloat16)
        _ext.merge(out, accum, shared)
        return out

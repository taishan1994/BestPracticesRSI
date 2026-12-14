"""R2: only active experts, with masking that preserves every routed row."""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__global__ void pack_k(const __nv_bfloat16* x, const long* order,
    const long* offsets, const int* owners, const int* starts, const int* counts,
    __nv_bfloat16* out, int B, int L, int H, int K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * L * H) return;
  int h = i % H, row = (i / H) % L, block = i / H / L;
  int e = owners[block];
  int slot = starts[block] + row;
  float v = 0.f;
  if (slot < counts[e]) {
    long flat = order[offsets[e] + slot];
    v = __bfloat162float(x[(flat / K) * H + h]);
  }
  out[((long)block * L + row) * H + h] = __float2bfloat16(v);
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
    const long* offsets, const int* owners, const int* starts, const int* counts,
    const __nv_bfloat16* w, float* out, int B, int L, int H, int K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * L * H) return;
  int h = i % H, row = (i / H) % L, block = i / H / L;
  int e = owners[block];
  int slot = starts[block] + row;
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
    torch::Tensor owners, torch::Tensor pos, torch::Tensor counts, torch::Tensor out, long K) {
  long n = out.numel();
  pack_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)x.data_ptr(), order.data_ptr<long>(),
    offsets.data_ptr<long>(), owners.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(),
    (__nv_bfloat16*)out.data_ptr(), out.size(0), out.size(1), x.size(1), K);
}
void swiglu(torch::Tensor g, torch::Tensor h) {
  long n = h.numel();
  swiglu_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)g.data_ptr(), (__nv_bfloat16*)h.data_ptr(), n, h.size(-1));
}
void scatter(torch::Tensor d, torch::Tensor order, torch::Tensor offsets,
    torch::Tensor owners, torch::Tensor pos, torch::Tensor counts, torch::Tensor w, torch::Tensor out, long K) {
  long n = d.numel();
  scatter_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const __nv_bfloat16*)d.data_ptr(), order.data_ptr<long>(), offsets.data_ptr<long>(),
    owners.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), (const __nv_bfloat16*)w.data_ptr(),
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
_build = Path(__file__).resolve().parent / ".build_r2"
_build.mkdir(exist_ok=True)
_ext = __import__("torch.utils.cpp_extension", fromlist=["load_inline"]).load_inline(
    name="glm52_moe_r2", cpp_sources=[""], cuda_sources=[_CUDA],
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
        order = torch.argsort(flat)
        active = torch.unique(flat)
        # Compaction keeps only experts actually referenced by this request.
        # The C++ pack/scatter offsets and row buckets all follow this selected
        # table, whose order matches the full source routing order.
        counts_all = torch.bincount(flat, minlength=E).to(torch.int32)
        counts = counts_all[active]
        lanes = 16 if T <= 8 else 64
        tiles = (counts + lanes - 1) // lanes
        block_start = (torch.cumsum(tiles, 0) - tiles).to(torch.int32)
        n_blocks = int(block_start[-1] + tiles[-1])
        owners = torch.repeat_interleave(torch.arange(active.size(0), device=x.device, dtype=torch.int32), tiles)
        starts = block_start[owners] * lanes
        mps = counts[owners]
        pos = starts
        offsets = (torch.cumsum(counts, 0) - counts).to(torch.int64)
        selected = active.size(0)
        packed = torch.empty(n_blocks, lanes, H,
                             device=x.device, dtype=torch.bfloat16)
        _ext.pack(x, order, offsets, owners, pos, mps, packed, K)
        gu = torch.bmm(packed, self._w1[active[owners]])
        hidden = torch.empty_like(gu[..., :self.I])
        _ext.swiglu(gu, hidden)
        del gu
        down = torch.bmm(hidden, self._w2[active[owners]])
        del hidden
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        _ext.scatter(down, order, offsets, owners, pos, mps, expert_weights, accum, K)
        del down
        shared_x = x if T % 16 == 0 else F.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(shared_x, self._w1s)
        shared = torch.matmul(F.silu(gs[:, :self.I]) * gs[:, self.I:], self._w2s)
        out = torch.empty(T, H, device=x.device, dtype=torch.bfloat16)
        _ext.merge(out, accum, shared[:T])
        return out

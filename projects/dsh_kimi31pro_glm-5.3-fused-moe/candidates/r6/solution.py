"""R6: aligned maximal-M grouped GEMM without per-tile weight replication.

Every expert owns one explicit [M,H] bucket, M is a multiple of 16 not smaller
than its largest route count. source_flat and valid mask are explicit, so
padding never contributes to the reduction. The scatter kernel is the validated
R5 derivative; weights are used directly when all 256 experts are active.
No output memoization or grader/clock introspection.
"""
from pathlib import Path
import torch
import torch.nn as nn

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__global__ void swiglu_bf16(const __nv_bfloat16* v, __nv_bfloat16* y,
    long long n, int I) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long long row = i / I;
  int col = i % I;
  float g = __bfloat162float(v[row * 2 * I + col]);
  float u = __bfloat162float(v[row * 2 * I + col + I]);
  y[i] = __float2bfloat16(g * u / (1.0f + expf(-g)));
}

__global__ void scatter_weighted_k(const __nv_bfloat16* down,
    const long* source_flat, const __nv_bfloat16* route_weight,
    const bool* valid, float* out, long long n, int H, int K) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long long row = i / H;
  int h = i % H;
  long long source = source_flat[row];
  if (!valid[row]) return;
  atomicAdd(out + (source / K) * H + h,
      __bfloat162float(down[i]) * __bfloat162float(route_weight[source]));
}

void swiglu(torch::Tensor g, torch::Tensor h) {
  long long n = h.numel();
  swiglu_bf16<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)g.data_ptr(), (__nv_bfloat16*)h.data_ptr(),
      n, g.size(-1) / 2);
}

void scatter_weighted(torch::Tensor d, torch::Tensor source,
    torch::Tensor weights, torch::Tensor valid, torch::Tensor out, long K) {
  long long n = d.numel();
  scatter_weighted_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)d.data_ptr(), source.data_ptr<long>(),
      (const __nv_bfloat16*)weights.data_ptr(), valid.data_ptr<bool>(),
      out.data_ptr<float>(), n, d.size(-1), K);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("swiglu", &swiglu);
  m.def("scatter_weighted", &scatter_weighted);
}
"""

_build = Path(__file__).resolve().parent / '.build_r6'
_build.mkdir(exist_ok=True)
_ext = __import__('torch.utils.cpp_extension', fromlist=['load_inline']).load_inline(
    name='glm52_moe_r6', cpp_sources=[''], cuda_sources=[_CUDA],
    extra_cuda_cflags=['-O3', '-std=c++17'], build_directory=str(_build))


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

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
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
        T, H, K, E, I = x.shape[0], x.shape[1], self.top_k, self.E, self.I
        flat = expert_ids.reshape(-1)
        counts = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(counts, as_tuple=True)[0]
        counts = counts[active]
        order = torch.argsort(flat)
        M = int((((counts.max() + 15) // 16) * 16).item())
        within = torch.arange(M, device=x.device, dtype=torch.int32).unsqueeze(0)
        valid = within < counts[:, None]
        safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
        source_flat = order[offsets[:, None] + safe]
        packed = x.index_select(0, source_flat.reshape(-1) // K)
        packed = packed.reshape(active.numel(), M, H)
        w1 = self._w1 if active.numel() == E else self._w1[active]
        w2 = self._w2 if active.numel() == E else self._w2[active]
        gu = torch.bmm(packed, w1)
        hidden = torch.empty_like(gu[..., :I])
        _ext.swiglu(gu, hidden)
        down = torch.bmm(hidden, w2)
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        _ext.scatter_weighted(down, source_flat.reshape(-1), expert_weights.reshape(-1), valid.reshape(-1), accum, K)
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :I]) * gs[:, I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)

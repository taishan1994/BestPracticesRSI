"""R4 correctness-first dense-index routing with authored CUDA SwiGLU.

This baseline deliberately uses ordinary torch index_select/index_add_ for
packing and scatter, plus BF16 grouped GEMMs. It leaves room to replace the
verified layout with fast CUDA block kernels after numerical confirmation.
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

__global__ void scatter_weighted_k(const __nv_bfloat16* __restrict__ down,
    const long* __restrict__ source_flat,
    const __nv_bfloat16* __restrict__ route_weight,
    const float* __restrict__ valid, float* __restrict__ out, int H, int K) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long row = i / H;
  int h = (int)(i % H);
  long long source = source_flat[row];
  float mask = valid[row];
  if (mask == 0.f) return;
  atomicAdd(out + (source / K) * H + h,
      __bfloat162float(down[i]) * __bfloat162float(route_weight[source]) * mask);
}

void scatter_weighted(torch::Tensor down, torch::Tensor source_flat,
                     torch::Tensor weight, torch::Tensor valid,
                     torch::Tensor out, long K) {
  long long n = down.numel();
  scatter_weighted_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)down.data_ptr(), source_flat.data_ptr<long>(),
      (const __nv_bfloat16*)weight.data_ptr(), valid.data_ptr<float>(),
      out.data_ptr<float>(), down.size(-1), K);
}

void swiglu(torch::Tensor input, torch::Tensor output) {
  long long n = output.numel();
  swiglu_bf16<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)input.data_ptr(), (__nv_bfloat16*)output.data_ptr(),
      n, input.size(-1) / 2);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("swiglu", &swiglu);
  m.def("scatter_weighted", &scatter_weighted);
}
"""

_build = Path(__file__).resolve().parent / '.build_r5'
_build.mkdir(exist_ok=True)
_ext = __import__('torch.utils.cpp_extension', fromlist=['load_inline']).load_inline(
    name='glm52_moe_r5', cpp_sources=[''], cuda_sources=[_CUDA],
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
        active = torch.bincount(flat, minlength=E).nonzero(as_tuple=True)[0]
        counts = counts[active]
        order = torch.argsort(flat)
        lanes = 16 if T <= 8 else 64
        tiles = (counts + lanes - 1) // lanes
        tile_start = (torch.cumsum(tiles, 0) - tiles).to(torch.int32)
        blocks = int(tile_start[-1] + tiles[-1])
        owners = torch.repeat_interleave(
            torch.arange(active.numel(), device=x.device, dtype=torch.int32), tiles)
        row = torch.arange(lanes, device=x.device, dtype=torch.int32).unsqueeze(0)
        # Do not use block-start offsets as expert-word offsets. Tile arithmetic
        # is explicit, so each row's active-expert start is reconstructed from
        # its owner and its global block index.
        owner_first_tile = torch.cat((torch.zeros(1, dtype=torch.int32, device=x.device),
                                      torch.cumsum(tiles, dim=0)[:-1].to(torch.int32)))
        tile_local = (torch.arange(blocks, device=x.device, dtype=torch.int32).unsqueeze(1)
                      - owner_first_tile[owners].unsqueeze(1))
        row_within = tile_local * lanes + row
        valid = row_within < counts[owners, None]
        safe_row = torch.minimum(row_within, (counts[owners, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
        source_flat = order[offsets[owners, None] + safe_row]
        tokens = source_flat.reshape(-1) // K
        packed = x.index_select(0, tokens).reshape(blocks, lanes, H)
        gu = torch.bmm(packed, self._w1[active[owners]])
        hidden = torch.empty_like(gu[..., :I])
        _ext.swiglu(gu, hidden)
        down = torch.bmm(hidden, self._w2[active[owners]])
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        _ext.scatter_weighted(down, source_flat.reshape(-1), expert_weights.reshape(-1), valid.to(torch.float32).reshape(-1), accum, K)
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :I]) * gs[:, I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)

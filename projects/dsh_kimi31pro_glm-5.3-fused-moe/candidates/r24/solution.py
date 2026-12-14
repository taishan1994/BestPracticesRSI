"""R22: contiguous CPU-to-device grouped GEMM parameter packing.

R20's original BF16 expert-table pointers, per-expert counts/coordinates,
weighted FP32 scatter, SwiGLU, shared expert, and smaller-token weighted-down
path are retained. Only the preparation of the device argument arrays changes:
the same coordinate, A/B/C/D pointer and leading-dimension values are packed
in one host staging buffer and uploaded into one device allocation. It does
not overwrite or cache current routed outputs or alter the active kernel tile.
"""

from pathlib import Path
import os
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_source = _HERE / "r24_cutlass_grouped.cu"
_build = _HERE / ".build_r24"
_build.mkdir(exist_ok=True)
if not _source.is_file():
    raise RuntimeError("R19 sidecar must adjoin solution.py: r24_cutlass_grouped.cu")

_ext = __import__("torch.utils.cpp_extension", fromlist=["load"]).load(
    name="glm52_moe_r24_grouped",
    sources=[str(_source)],
    extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
    extra_include_paths=[
        "/opt/pytorch/pytorch/third_party/cutlass/include",
        "/opt/pytorch/pytorch/third_party/cutlass/tools/util/include",
    ],
    build_directory=str(_build),
    verbose=bool(int(os.environ.get("GLM52_R19_BUILD_VERBOSE", "0"))),
)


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

    def _r7_large(self, x, expert_ids, expert_weights, flat, K, E, H):
        """Byte-for-byte-sequence port of R7 T>16 forward body."""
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
        hidden = torch.empty_like(gu[..., :self.I])
        _ext.swiglu(gu, hidden)
        down = torch.bmm(hidden, w2)
        accum = torch.zeros(x.shape[0], H, device=x.device, dtype=torch.float32)
        _ext.scatter_weighted(down, source_flat.reshape(-1), expert_weights.reshape(-1),
                              valid.reshape(-1), accum, K)
        sx = x if x.shape[0] % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -x.shape[0] % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :self.I]) * gs[:, self.I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:x.shape[0]]).to(torch.bfloat16)

    def _start_shared_low(self, sx):
        """Launch shared math independently; only reuse the stream resource."""
        if getattr(self, "_shared_stream", None) is None:
            self._shared_stream = torch.cuda.Stream(device=sx.device)
        side = self._shared_stream
        main = torch.cuda.current_stream(device=sx.device)
        # sx and shared parameters are prepared on the caller's main stream.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            gs = torch.matmul(sx, self.w1_shared[0].T)
            hs = nn.functional.silu(gs[..., :self.I]) * gs[..., self.I:]
            shared = torch.matmul(hs, self.w2_shared[0].T)
        return shared

    def _low_token(self, x, expert_ids, expert_weights, flat, K, E, H):
        sx = x if x.shape[0] % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -x.shape[0] % 16))
        # Shared expert reads only current input and its own BF16 parameters.
        # Complete shared math is issued before host-side routing metadata prep.
        shared = self._start_shared_low(sx)
        counts = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(counts, as_tuple=True)[0]
        counts = counts[active]
        # Keep R7's stable same-expert order; only pad/clamped positions are
        # removed. top_k assignment and cumulative expert ownership are exact.
        source_flat = torch.argsort(flat, stable=True).contiguous()
        packed = x.index_select(0, source_flat // K)
        down = _ext.grouped_routed(packed, self.w1_routed, self.w2_routed,
                                   active, counts)
        accum = torch.zeros(x.shape[0], H, device=x.device, dtype=torch.float32)
        # Compact rows are all valid before SwiGLU/down. The C++ masked helper
        # retains valid as an explicit all-true guard for structural parity.
        valid = torch.ones(flat.numel(), device=x.device, dtype=torch.bool)
        _ext.scatter_weighted(down, source_flat, expert_weights.reshape(-1),
                              valid, accum, K)
        # Return on the caller's stream only after the shared down computation
        # has completed. This dependency must not be elided for async speed.
        torch.cuda.current_stream(device=x.device).wait_stream(self._shared_stream)
        return (accum + shared[:x.shape[0]]).to(torch.bfloat16)

    def forward(self, x, expert_ids, expert_weights):
        T, H, K, E, I = x.shape[0], x.shape[1], self.top_k, self.E, self.I
        if T <= 16 and H == 4096 and I == 2048:
            return _ext.small_moe(x, self.w1_routed, self.w2_routed,
                                  self.w1_shared[0], self.w2_shared[0], expert_ids, expert_weights)
        if not self._ready and T > 512:
            self._prepare()
        flat = expert_ids.reshape(-1)
        if 16 < T <= 512:
            return self._low_token(x, expert_ids, expert_weights, flat, K, E, H)
        return self._r7_large(x, expert_ids, expert_weights, flat, K, E, H)

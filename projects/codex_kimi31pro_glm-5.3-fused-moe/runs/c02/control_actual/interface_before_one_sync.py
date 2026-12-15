"""Correctness control for the original CUDA MoE implementation.

This selects the real routed experts using GPU sort, packs them on device,
and executes every selected expert table. The GEMM portion is a control path,
not an optimized grouped kernel. Never invoke the upstream solution traces.
"""
from pathlib import Path

import torch
from torch import nn
from torch.utils.cpp_extension import load

class Model(nn.Module):
    def __init__(self, T, E, top_k, n_shared, H, I):
        super().__init__()
        if (H, I) != (4096, 2048):
            raise ValueError("This specialized operator expects H=4096, I=2048")
        self.T, self.E, self.top_k, self.n_shared = T, E, top_k, n_shared
        self.w1_routed = nn.Parameter(torch.empty(E, 2*I, H, dtype=torch.bfloat16))
        self.w2_routed = nn.Parameter(torch.empty(E, H, I, dtype=torch.bfloat16))
        self.w1_shared = nn.Parameter(torch.empty(n_shared, 2*I, H, dtype=torch.bfloat16))
        self.w2_shared = nn.Parameter(torch.empty(n_shared, H, I, dtype=torch.bfloat16))
        self._ext = None
        self._build_dir.mkdir(exist_ok=True, parents=True)

    @property
    def _build_dir(self):
        return Path.home() / ".cache" / "glm52_rsi" / "control_v1"

    def _load_native(self):
        if self._ext is None:
            source = Path(__file__).with_name("glm52_fused_moe_solution.cu")
            self._ext = load(
                name="glm52_control_v2",
                sources=[str(source)],
                extra_cflags=["-O3", "--std=c++17"],
                extra_cuda_cflags=["-O3"],
                build_directory=str(self._build_dir),
                verbose=True,
            )

    def forward(self, x, expert_ids, expert_weights):
        self._load_native()
        if x.dtype != torch.bfloat16 or x.device.type != "cuda":
            raise TypeError("BF16 CUDA input required")
        if x.stride() != (self.w1_shared.size(2), 1) or not expert_ids.is_contiguous() or not expert_weights.is_contiguous():
            raise ValueError("Contiguous benchmark inputs required")
        return native_forward(self, x, expert_ids, expert_weights)

def native_forward(model, x, ids, weights):
    ext = model._ext
    k = model.top_k
    t = x.shape[0]
    packed_ids = torch.argsort(ids.reshape(-1), stable=True)
    routes = packed_ids.to(torch.int32).contiguous()
    expert_id_per_row = ids.reshape(-1).index_select(0, packed_ids)
    counts = torch.bincount(expert_id_per_row, minlength=model.E)
    offsets = torch.zeros(model.E, dtype=counts.dtype, device=counts.device)
    if model.E > 1:
        offsets[1:] = counts.cumsum(0)[:-1]
    packed_x = ext.gather(x, routes)
    # Shared expert computation is retained as individual GEMMs with the custom
    # CUDA activation. The first output directly initializes the FP32 accumulator.
    shared_acc = None
    for s in range(len(model.w1_shared)):
        gu = x @ model.w1_shared[s].transpose(0, 1)
        h = ext.activate(gu)
        shared_y = h @ model.w2_shared[s].transpose(0, 1)
        if shared_acc is None:
            shared_acc = torch.zeros_like(shared_y, dtype=torch.float32)
        shared_acc = ext.init_shared(shared_y, shared_acc, False)
    # FP32 accumulator is in shared_acc. Each routed expert bucket is reduced separately.
    start = 0
    for e in range(model.E):
        count = int(counts[e].item())
        if count == 0:
            continue
        rows = packed_x.narrow(0, start, count)
        gu = rows @ model.w1_routed[e].transpose(0, 1)
        h = ext.activate(gu)
        y = h @ model.w2_routed[e].transpose(0, 1)
        route_subset = routes.narrow(0, start, count)
        row_weights = weights.reshape(-1)
        shared_acc = ext.routed_reduce(y, route_subset, row_weights, shared_acc)
        # Reduce each expert bucket into its original tokens, preserving every
        # token--expert--weight tuple, even for IDs shared by multiple tokens.
        # Native CUDA reduction writes all rows in routed_reduce.
        start += count
    return ext.to_bf16(shared_acc)

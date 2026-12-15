"""R0: real CUDA routing and cuBLAS grouped-MoE baseline."""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_HERE = Path(__file__).resolve().parent
_BUILD_DIR = os.environ.get("KERNELBENCH_BUILD_DIR")
if _BUILD_DIR:
    Path(_BUILD_DIR).mkdir(parents=True, exist_ok=True)

_ext = load_inline(
    name="glm52_moe_r000_cublas_grouped",
    cpp_sources=[
        "torch::Tensor moe_forward(torch::Tensor x, torch::Tensor expert_ids, "
        "torch::Tensor expert_weights, torch::Tensor w1_routed, "
        "torch::Tensor w2_routed, torch::Tensor w1_shared, "
        "torch::Tensor w2_shared, const std::vector<torch::Tensor>& workspace);"
    ],
    cuda_sources=[(_HERE / "moe_grouped.cu").read_text()],
    functions=["moe_forward"],
    with_cuda=True,
    build_directory=_BUILD_DIR,
    extra_cuda_cflags=["-O3", "-lineinfo"],
    extra_ldflags=["-lcublas"],
    verbose=os.environ.get("KERNELBENCH_VERBOSE_BUILD") == "1",
)


class Model(nn.Module):
    def __init__(self, T, E, top_k, n_shared, H, I):
        super().__init__()
        self.T, self.E, self.top_k = T, E, top_k
        self.n_shared, self.H, self.I = n_shared, H, I
        # The official loader strictly replaces every parameter.  Initialize on
        # the target GPU rather than spending minutes generating unused CPU RNG.
        options = {"dtype": torch.bfloat16, "device": "cuda:0"}
        self.w1_routed = nn.Parameter(torch.empty(E, 2 * I, H, **options))
        self.w2_routed = nn.Parameter(torch.empty(E, H, I, **options))
        self.w1_shared = nn.Parameter(torch.empty(n_shared, 2 * I, H, **options))
        self.w2_shared = nn.Parameter(torch.empty(n_shared, H, I, **options))
        for parameter in self.parameters():
            nn.init.normal_(parameter, std=0.02)
        self._workspaces = {}

    def forward(self, x, expert_ids, expert_weights):
        key = (x.shape[0], x.get_device(),
               torch.cuda.current_stream(x.get_device()).cuda_stream)
        workspace = self._workspaces.get(key)
        if workspace is None:
            bf16 = {"dtype": torch.bfloat16, "device": x.device}
            int32 = {"dtype": torch.int32, "device": x.device}
            int64 = {"dtype": torch.int64, "device": x.device}
            rows, routed = x.shape[0] * 9, x.shape[0] * 8
            workspace = (
                torch.empty(256, **int32), torch.empty(257, **int32),
                torch.empty(256, **int32), torch.empty(routed, **int32),
                *(torch.empty(257, **int64) for _ in range(6)),
                torch.empty(routed, 4096, **bf16),
                torch.empty(rows, 4096, **bf16),
                torch.empty(rows, 2048, **bf16),
                torch.empty(rows, 4096, **bf16),
            )
            self._workspaces[key] = workspace
        return _ext.moe_forward(
            x, expert_ids, expert_weights,
            self.w1_routed, self.w2_routed, self.w1_shared, self.w2_shared,
            workspace,
        )

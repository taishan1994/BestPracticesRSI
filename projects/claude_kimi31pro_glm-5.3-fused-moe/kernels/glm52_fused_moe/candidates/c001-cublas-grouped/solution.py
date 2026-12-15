"""C001: CUDA routing and epilogues with cuBLAS grouped BF16 GEMMs."""
from pathlib import Path
import os

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
_ext = load(
    name="glm52_moe_c001",
    sources=[str(Path(__file__).resolve().with_name("moe_cuda.cu"))],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    extra_ldflags=["-lcublas"],
    verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
)


class Model(nn.Module):
    def __init__(self, T: int, E: int, top_k: int, n_shared: int, H: int, I: int):
        super().__init__()
        self.T, self.E, self.top_k = T, E, top_k
        self.n_shared, self.H, self.I = n_shared, H, I
        self.w1_routed = nn.Parameter(torch.empty(E, 2 * I, H, dtype=torch.bfloat16))
        self.w2_routed = nn.Parameter(torch.empty(E, H, I, dtype=torch.bfloat16))
        self.w1_shared = nn.Parameter(torch.empty(n_shared, 2 * I, H, dtype=torch.bfloat16))
        self.w2_shared = nn.Parameter(torch.empty(n_shared, H, I, dtype=torch.bfloat16))
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)
        self._workspace = None
        self._workspace_device = None

    def _ensure_workspace(self, device: torch.device) -> None:
        if self._workspace is None or self._workspace_device != str(device):
            self._workspace = torch.empty(
                _ext.workspace_bytes(self.T), dtype=torch.uint8, device=device
            )
            self._workspace_device = str(device)

    def forward(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        expert_weights: torch.Tensor,
    ) -> torch.Tensor:
        self._ensure_workspace(x.device)
        return _ext.forward(
            x,
            expert_ids,
            expert_weights,
            self.w1_routed,
            self.w2_routed,
            self.w1_shared,
            self.w2_shared,
            self._workspace,
        )

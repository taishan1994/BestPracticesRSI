"""C010: device-generated grouped metadata with the fixed weight leading dimension."""
from pathlib import Path
import os

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
_REPO = Path(__file__).resolve().parents[5]
_ext = load(
    name="glm52_moe_c010_device_groups_lda",
    sources=[str(Path(__file__).resolve().with_name("moe_fused_silu.cu"))],
    build_directory=os.environ.get("KERNELBENCH_BUILD_DIR"),
    extra_cflags=["-O3", f"-I{_REPO / 'third_party/cutlass-4.3.5/include'}"],
    extra_cuda_cflags=[
        "-O3", "-lineinfo",
        f"-I{_REPO / 'third_party/cutlass-4.3.5/include'}",
    ],
    extra_ldflags=["-lcublas"],
    verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
)


class Model(nn.Module):
    def __init__(self, T: int, E: int, top_k: int, n_shared: int, H: int, I: int):
        super().__init__()
        self.T, self.E, self.top_k = T, E, top_k
        self.n_shared, self.H, self.I = n_shared, H, I
        options = {"dtype": torch.bfloat16, "device": "cuda:0"}
        self.w1_routed = nn.Parameter(torch.empty(E, 2 * I, H, **options))
        self.w2_routed = nn.Parameter(torch.empty(E, H, I, **options))
        self.w1_shared = nn.Parameter(torch.empty(n_shared, 2 * I, H, **options))
        self.w2_shared = nn.Parameter(torch.empty(n_shared, H, I, **options))
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)
        self._workspaces = {}
        self._packed_weights = ()
        self._packed_key = None

    def load_state_dict(self, *args, **kwargs):
        try:
            return super().load_state_dict(*args, **kwargs)
        finally:
            self._packed_weights = ()
            self._packed_key = None

    def _apply(self, fn, recurse=True):
        model = super()._apply(fn, recurse)
        model._packed_weights = ()
        model._packed_key = None
        return model

    def _get_packed_weights(self):
        parameters = (self.w1_routed, self.w2_routed, self.w1_shared, self.w2_shared)
        key = tuple((id(p), p._version) for p in parameters)
        if key != self._packed_key:
            with torch.no_grad():
                self._packed_weights = tuple(_ext.pack_weights(*parameters))
            self._packed_key = key
        return self._packed_weights

    def forward(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        expert_weights: torch.Tensor,
    ) -> torch.Tensor:
        key = (x.shape[0], x.get_device(),
               torch.cuda.current_stream(x.get_device()).cuda_stream)
        workspace = self._workspaces.get(key)
        if workspace is None:
            workspace = torch.empty(
                _ext.workspace_bytes(x.shape[0]), dtype=torch.uint8, device=x.device
            )
            self._workspaces[key] = workspace
        packed = self._get_packed_weights()
        return _ext.forward(
            x,
            expert_ids,
            expert_weights,
            *packed,
            workspace,
        )

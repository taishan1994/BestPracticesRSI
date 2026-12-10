"""Tensor bindings for the cooperative W4A16 MoE phases."""
import ctypes as ct
import os
from pathlib import Path

import torch

from cooperative_kda import INT4_GROUP_WORDS, Projection, pack_projection, projection_split_k

_PTR = ct.c_void_p


class Arguments(ct.Structure):
    _fields_ = [
        ("input", _PTR), ("router", _PTR), ("gate_up", Projection), ("down", Projection),
        ("ids", _PTR), ("route_weights", _PTR), ("partials", _PTR),
        ("activation", _PTR), ("output", _PTR),
    ]


class CooperativeMoE:
    def __init__(self, layer, library, affine=False):
        self.router = layer.router.weight.detach().contiguous()
        self.device = self.router.device
        self.lib = ct.CDLL(str(Path(library).resolve()))
        try:
            uses_mma = self.lib.kld_moe_mma_layout
        except AttributeError:
            self.tensor_core = False
        else:
            uses_mma.argtypes = ()
            uses_mma.restype = ct.c_int
            self.tensor_core = uses_mma()
        self.gate_up_buffers = self.pack((layer.gate, layer.up), (layer.s_gate, layer.s_up),
                                         self.tensor_core)
        self.down_buffers = self.pack((layer.down,), (layer.s_down,), self.tensor_core)
        self.gate_up = Projection(*(t.data_ptr() for t in self.gate_up_buffers))
        self.down = Projection(*(t.data_ptr() for t in self.down_buffers))
        self.launch = self.get_launcher(affine)

    def get_launcher(self, affine):
        if affine and self.tensor_core:
            raise ValueError("Affine screening requires the scalar layout")
        launch = self.lib.launch_moe_affine if affine else self.lib.launch_moe
        launch.argtypes = (ct.POINTER(Arguments), ct.c_int, _PTR)
        launch.restype = ct.c_int
        return launch

    @staticmethod
    def pack(routed, shared, tensor_core=False):
        def one(name):
            left = torch.cat([getattr(layer, name) for layer in routed], dim=2)
            right = torch.cat([getattr(layer, name) for layer in shared], dim=2)
            return torch.cat((left, right), dim=0).transpose(1, 2)

        weights, scales, zeros = (one(name) for name in ("w_q", "scales", "zeros"))
        return pack_projection(weights, scales, zeros, tensor_core)

    def allocate(self):
        extra_partials = 9 * (1024 // 128) * INT4_GROUP_WORDS if self.tensor_core == 4 else 0
        splits = 2304 // projection_split_k(self.lib)
        return (
            torch.empty(9, device=self.device, dtype=torch.int32),
            torch.empty(9, device=self.device, dtype=torch.float32),
            torch.empty(9 * 2048 * splits + extra_partials, device=self.device, dtype=torch.float32),
            torch.empty(9216, device=self.device, dtype=torch.bfloat16),
        )

    def step(self, x, scratch):
        x = x.contiguous()
        result = torch.empty_like(x)
        args = Arguments(x.data_ptr(), self.router.data_ptr(), self.gate_up, self.down,
                         *(t.data_ptr() for t in scratch), result.data_ptr())
        stream = torch.cuda.current_stream(self.device)
        status = self.launch(ct.byref(args), self.device.index, stream.cuda_stream)
        if status:
            raise RuntimeError(f"cooperative MoE launch: CUDA error {status}")
        return result


def bind_moe(model):
    blocks = model.blocks[3:] if hasattr(model, "kda_prefix") else model.blocks
    for block in blocks:
        native = CooperativeMoE(block.moe, os.environ["KLD_MOE_LIBRARY"])
        scratch = native.allocate()

        def step(x, native=native, scratch=scratch):
            return native.step(x, scratch)

        block.moe.step = step

"""Join three KDA+MoE blocks in a cooperative launch, keeping MLA separate."""
import ctypes as ct
import os

import torch

from cooperative_kda import Arguments as KDAArgs, CooperativeKDA
from cooperative_moe import Arguments as MoEArgs, CooperativeMoE

_PTR = ct.c_void_p
_KEYS = ("S", "cq", "ck", "cv")


class Layer(ct.Structure):
    _fields_ = [
        ("input", _PTR), ("attention_norm", _PTR), ("moe_norm", _PTR),
        ("attention", KDAArgs), ("moe", MoEArgs), ("result", _PTR),
    ]


class Arguments(ct.Structure):
    _fields_ = [("layers", Layer * 3)]


class BoundLayer:
    def __init__(self, block, library):
        self.attention = CooperativeKDA(block.attn, library)
        self.moe = CooperativeMoE(block.moe, library)
        self.attention_norm = block.attn_norm.detach().contiguous()
        self.moe_norm = block.moe_norm.detach().contiguous()
        self.attention_scratch = self.attention.allocate()
        self.moe_scratch = self.moe.allocate()
        self.values = tuple(torch.empty_like(self.attention_norm) for _ in range(4))

    def pack(self, x, state, result):
        attn_input, moe_input, attn_result, moe_result = self.values
        state_matrix, *windows = state
        native = self.attention
        attention = KDAArgs(
            attn_input.data_ptr(), native.qkvg, native.output, native.beta.data_ptr(),
            native.conv.data_ptr(), state_matrix.data_ptr(),
            (_PTR * 3)(*(w.data_ptr() for w in windows)),
            *(t.data_ptr() for t in self.attention_scratch), attn_result.data_ptr(),
        )
        moe = MoEArgs(moe_input.data_ptr(), self.moe.router.data_ptr(), self.moe.gate_up,
                      self.moe.down, *(t.data_ptr() for t in self.moe_scratch),
                      moe_result.data_ptr())
        return Layer(x.data_ptr(), self.attention_norm.data_ptr(), self.moe_norm.data_ptr(),
                     attention, moe, result.data_ptr())


class KDAPrefix:
    def __init__(self, blocks, library):
        if len(blocks) != 3 or any(block.kind != "K" for block in blocks):
            raise ValueError("Expected three KDA blocks")
        self.layers = [BoundLayer(block, library) for block in blocks]
        self.lib = self.layers[0].attention.lib
        self.launch = self.lib.launch_kda_prefix
        self.launch.argtypes = (ct.POINTER(Arguments), ct.c_int, _PTR)
        self.launch.restype = ct.c_int
        self.temporary = tuple(torch.empty_like(self.layers[0].attention_norm) for _ in range(2))

    def step(self, x, states):
        x = x.contiguous()
        result = torch.empty_like(x)
        arguments = []
        prepared = [[state[key].contiguous() for key in _KEYS] for state in states]
        for layer, src, dst, state in zip(self.layers, (x, *self.temporary),
                                          (*self.temporary, result), prepared):
            arguments.append(layer.pack(src, state, dst))
        args = Arguments((Layer * 3)(*arguments))
        stream = torch.cuda.current_stream(x.device)
        code = self.launch(ct.byref(args), x.device.index, stream.cuda_stream)
        if code:
            raise RuntimeError(f"cooperative KDA prefix launch: CUDA error {code}")
        for state, values in zip(states, prepared):
            state.update(zip(_KEYS, values))
        return result


def bind_prefix(model):
    model.kda_prefix = KDAPrefix(model.blocks[:3], os.environ["KLD_PREFIX_LIBRARY"])

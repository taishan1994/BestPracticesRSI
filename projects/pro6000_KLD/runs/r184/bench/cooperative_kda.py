"""Bind the native cooperative KDA phase to the benchmark's tensor layout."""
import ctypes as ct
import os
from pathlib import Path

import torch

_POINTER = ct.c_void_p
INT4_GROUP_WORDS = 34
INT4_MAX_DENSE_GROUPS = 128


class Projection(ct.Structure):
    _fields_ = [(name, _POINTER) for name in ("weights", "scales", "zeros")]


class Arguments(ct.Structure):
    _fields_ = [
        ("input", _POINTER), ("qkvg", Projection), ("output", Projection),
        ("beta_weights", _POINTER), ("conv_weights", _POINTER), ("state", _POINTER),
        ("windows", _POINTER * 3), ("partials", _POINTER), ("projections", _POINTER),
        ("recurrent_output", _POINTER), ("result", _POINTER),
    ]

def tile_packed_weights(weights, layout=1):
    out, packed_k = weights.shape[-2:]
    chunk = 32 if layout == 4 else 8
    width = 16 if layout in (5, 6, 7) else 8
    tiled = weights.unflatten(-2,(out//width,width)).unflatten(-1,(packed_k//chunk,chunk)).transpose(-3,-2)
    if layout == 2:
        tiled = tiled.unflatten(-1,(2,4)).transpose(-1,-2)
    if layout == 4:
        tiled = tiled.bitwise_xor(0x88)
    if layout in (6, 7):
        # Order bytes by lane row, lane pair, row half and K half.
        tiled = tiled.unflatten(-2, (2, 8)).unflatten(-1, (2, 4)).movedim((-4, -2), (-2, -1))
    if layout == 7:
        # Four K chunks for the same lane form one aligned 16-byte load.
        tiled = tiled.unflatten(-5, (packed_k // 32, 4)).movedim(-5, -3)
    return tiled.contiguous()


def pack_projection(weights, scales, zeros, layout):
    packed = tile_packed_weights(weights, layout) if layout else weights.contiguous()
    if layout in (3, 4, 5, 6, 7):
        width = 16 if layout in (5, 6, 7) else 8

        def tile_parameter(parameter):
            cols = parameter.shape[-2]
            return parameter.unflatten(-2, (cols // width, width)).transpose(-1, -2).contiguous()

        biases = (8.0 - zeros.float() if layout == 4 else 128.0 + zeros.float()).to(zeros.dtype)
        return packed, tile_parameter(scales), tile_parameter(biases)
    return packed, scales.contiguous(), zeros.contiguous()


def uses_dense_mma(lib):
    try:
        query = lib.kld_projection_mma_layout
    except AttributeError:
        return False
    query.argtypes = ()
    query.restype = ct.c_int
    return query()


def projection_split_k(lib):
    try:
        query = lib.kld_split_k
    except AttributeError:
        return 256
    query.argtypes = ()
    query.restype = ct.c_int
    return query()


class CooperativeKDA:
    def __init__(self, layer, library):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        tensor_core = uses_dense_mma(self.lib)
        self.split_k = projection_split_k(self.lib)
        self.extra_partials = INT4_MAX_DENSE_GROUPS * INT4_GROUP_WORDS if tensor_core == 4 else 0
        prepare_words = getattr(self.lib, "kld_kda_prepare_words", None)
        if prepare_words is not None:
            prepare_words.argtypes = ()
            prepare_words.restype = ct.c_int
            self.extra_partials += prepare_words()
        self.weight_buffers = self.pack(layer.q_proj,layer.k_proj,layer.v_proj,layer.g_proj,
                                        tensor_core=tensor_core)
        self.output_buffers = self.pack(layer.o_proj,tensor_core=tensor_core)
        self.beta = layer.beta_proj.weight.detach().contiguous()
        self.conv = layer.conv_w.detach().contiguous()
        self.device = self.beta.device
        self.launch = self.lib.launch_kda
        self.launch.argtypes = (ct.POINTER(Arguments), ct.c_int, _POINTER)
        self.launch.restype = ct.c_int
        self.qkvg = Projection(*(t.data_ptr() for t in self.weight_buffers))
        self.output = Projection(*(t.data_ptr() for t in self.output_buffers))

    @staticmethod
    def pack(*layers, tensor_core=False):
        weights, scales, zeros = (torch.cat([getattr(layer,name) for layer in layers],dim=1).T
                                  for name in ("w_q","scales","zeros"))
        return pack_projection(weights, scales, zeros, tensor_core)

    def allocate(self):
        # Independent scratch may be used for each invocation stream.
        return (
            torch.empty(16384 * (2304 // self.split_k) + self.extra_partials,
                        device=self.device, dtype=torch.float32),
            torch.empty(16384, device=self.device, dtype=torch.bfloat16),
            torch.empty(4096, device=self.device, dtype=torch.bfloat16),
        )

    def step(self, x, state, scratch):
        # The view layout of old windows can be non-contiguous for external callers.
        x = x.contiguous()
        matrix = state["S"].contiguous()
        windows = [state[key].contiguous() for key in ("cq", "ck", "cv")]
        result = torch.empty_like(x)
        args = Arguments(
            x.data_ptr(), self.qkvg, self.output, self.beta.data_ptr(), self.conv.data_ptr(),
            matrix.data_ptr(), (_POINTER * 3)(*(t.data_ptr() for t in windows)),
            *(t.data_ptr() for t in scratch), result.data_ptr(),
        )
        stream = torch.cuda.current_stream(self.device)
        status = self.launch(ct.byref(args), self.device.index, stream.cuda_stream)
        if status:
            raise RuntimeError(f"cooperative KDA launch: CUDA error {status}")
        state.update(zip(("S", "cq", "ck", "cv"), (matrix, *windows)))
        return result


def bind_kda(model):
    for block in model.blocks:
        if block.kind == "K":
            native = CooperativeKDA(block.attn, os.environ["KLD_KDA_LIBRARY"])
            scratch = native.allocate()

            def step(x, state, native=native, scratch=scratch):
                return native.step(x, state, scratch)

            block.attn.step = step

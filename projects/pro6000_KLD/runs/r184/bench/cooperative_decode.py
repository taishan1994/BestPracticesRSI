"""Bindings for a single cooperative kernel over the four-layer decode motif."""
import ctypes as ct
import os

import torch

from cooperative_kda import (
    INT4_GROUP_WORDS,
    INT4_MAX_DENSE_GROUPS,
    CooperativeKDA,
    Projection,
    pack_projection,
    projection_split_k,
    uses_dense_mma,
)
from cooperative_moe import Arguments as MoEArgs, CooperativeMoE
from kda_prefix import Arguments as PrefixArgs, BoundLayer, Layer

_PTR = ct.c_void_p
_KEYS = ("S", "cq", "ck", "cv")
_WIDTH = 576
_TILE = 64


def mla_tile_dtype(library):
    tile_value_bytes = getattr(library, "kld_mla_tile_value_bytes", None)
    if tile_value_bytes is None:
        return torch.float32
    tile_value_bytes.argtypes = ()
    tile_value_bytes.restype = ct.c_int
    return {2: torch.bfloat16, 4: torch.float32}[tile_value_bytes()]


def mla_packed_tile_min_length(library):
    packed_min_length = getattr(library, "kld_mla_packed_tile_min_length", None)
    if packed_min_length is None:
        return None
    packed_min_length.argtypes = ()
    packed_min_length.restype = ct.c_int
    return packed_min_length()


class MLAArgs(ct.Structure):
    _fields_ = [
        ("input", _PTR), ("qkv", Projection), ("v", Projection), ("output", Projection),
        ("kb", _PTR), ("kb_scale", _PTR), ("kb_zero", _PTR), ("old_latent", _PTR),
        ("old_rope", _PTR), ("cache", _PTR), ("length", ct.c_int),
        ("old_latent_stride", ct.c_int), ("old_rope_stride", ct.c_int), ("copy_history", ct.c_int),
        ("partials", _PTR), ("first", _PTR), ("query", _PTR), ("weighted", _PTR),
        ("maxima", _PTR), ("sums", _PTR), ("factors", _PTR), ("latent", _PTR),
        ("values", _PTR), ("result", _PTR),
    ]


class Arguments(ct.Structure):
    _fields_ = [
        ("prefix", PrefixArgs), ("mla_input", _PTR), ("attention_norm", _PTR),
        ("moe_norm", _PTR), ("attention", MLAArgs), ("moe", MoEArgs), ("output", _PTR),
        ("trace", _PTR),
    ]


class BoundMLA:
    def __init__(self, block, library):
        self.attention_norm = block.attn_norm.detach().contiguous()
        self.moe_norm = block.moe_norm.detach().contiguous()
        self.device = self.attention_norm.device
        self.moe = CooperativeMoE(block.moe, library)
        self.moe_scratch = self.moe.allocate()
        layer = block.attn
        tensor_core = uses_dense_mma(self.moe.lib)
        self.qkv_weights = CooperativeKDA.pack(layer.q_proj,layer.kv_a,tensor_core=tensor_core)
        self.output_weights = CooperativeKDA.pack(layer.o_proj,tensor_core=tensor_core)
        self.kb = tuple(getattr(layer.kv_b, key) for key in ("w_q", "scales", "zeros"))
        value_weights = (t.reshape(t.shape[0],32,256)[:, :,128:].reshape(t.shape[0],4096)
                         .T for t in self.kb)
        self.v_weights = pack_projection(*value_weights, tensor_core)
        self.qkv = Projection(*(t.data_ptr() for t in self.qkv_weights))
        self.v = Projection(*(t.data_ptr() for t in self.v_weights))
        self.output = Projection(*(t.data_ptr() for t in self.output_weights))
        self.input, self.result, self.moe_input, self.moe_result = (
            torch.empty_like(self.attention_norm) for _ in range(4))
        # The Q/KV concatenation requires more partials than the output phase.
        extra_partials = INT4_MAX_DENSE_GROUPS * INT4_GROUP_WORDS if tensor_core == 4 else 0
        splits = 2304 // projection_split_k(self.moe.lib)
        self.partials = self.empty(6720*splits+extra_partials, torch.float32)
        self.first = self.empty(6720)
        self.query = self.empty(32*_WIDTH)
        self.latent = self.empty(32*512)
        self.values = self.empty(32*128)
        self.scratch = ()
        self.tiles = 0
        tile_tokens = getattr(self.moe.lib, "kld_mla_tile_tokens", None)
        self.tile_tokens = _TILE
        if tile_tokens is not None:
            tile_tokens.argtypes = ()
            tile_tokens.restype = ct.c_int
            self.tile_tokens = tile_tokens()
        self.tile_dtype = mla_tile_dtype(self.moe.lib)
        self.packed_tile_min_length = mla_packed_tile_min_length(self.moe.lib)

    def empty(self, size, dtype=torch.bfloat16):
        return torch.empty(size, device=self.device, dtype=dtype)

    def buffers(self, state):
        latent, rope = state["c_kv"], state["k_rope"]
        length = latent.shape[0]
        storage = state.get("_kld_cache")
        padded_rows = (length // self.tile_tokens + 1) * self.tile_tokens
        can_append = (storage is not None and storage.shape[0] >= padded_rows
                      and latent.data_ptr() == storage.data_ptr()
                      and rope.data_ptr() == storage[:,512:].data_ptr()
                      and latent.stride(0) == rope.stride(0) == _WIDTH)
        if not can_append:
            rows = max(self.tile_tokens, 1 << length.bit_length())
            storage = self.empty((rows, _WIDTH))
        tiles = storage.shape[0] // self.tile_tokens
        tile_dtype = self.tile_dtype
        if self.packed_tile_min_length is not None and length >= self.packed_tile_min_length:
            tile_dtype = torch.bfloat16
        if self.tiles < tiles or not self.scratch or self.scratch[0].dtype != tile_dtype:
            self.scratch = (self.empty(tiles*32*512, tile_dtype), *(
                self.empty(tiles*32, torch.float32) for _ in range(3)))
            self.tiles = tiles
        return latent, rope, storage, not can_append

    def pack(self, buffers):
        old_latent, old_rope, cache, copy_history = buffers
        attention = MLAArgs(
            self.input.data_ptr(), self.qkv, self.v, self.output, *(t.data_ptr() for t in self.kb),
            old_latent.data_ptr(), old_rope.data_ptr(), cache.data_ptr(), old_latent.shape[0],
            old_latent.stride(0), old_rope.stride(0), copy_history,
            self.partials.data_ptr(), self.first.data_ptr(), self.query.data_ptr(),
            *(t.data_ptr() for t in self.scratch),
            self.latent.data_ptr(), self.values.data_ptr(), self.result.data_ptr())
        moe = MoEArgs(self.moe_input.data_ptr(), self.moe.router.data_ptr(), self.moe.gate_up,
                      self.moe.down, *(t.data_ptr() for t in self.moe_scratch),
                      self.moe_result.data_ptr())
        return attention, moe


class Decode:
    def __init__(self, model, library):
        self.layers = [BoundLayer(layer, library) for layer in model.blocks[:3]]
        self.mla = BoundMLA(model.blocks[3], library)
        self.temporary = tuple(torch.empty_like(self.mla.attention_norm) for _ in range(3))
        self.lib = self.layers[0].attention.lib
        self.launch = self.lib.launch_kld_decode_tuned
        self.launch.argtypes = (ct.POINTER(Arguments), ct.c_int, _PTR, ct.c_int)
        self.launch.restype = ct.c_int
        self.prepare_grid = getattr(self.lib, "kld_prepare_decode_grid", None)
        if self.prepare_grid is not None:
            self.prepare_grid.argtypes = (ct.c_int, ct.c_int, ct.POINTER(ct.c_int))
            self.prepare_grid.restype = ct.c_int
            self.launch_grid = self.lib.launch_kld_decode_grid
            self.launch_grid.argtypes = (ct.POINTER(Arguments), _PTR, ct.c_int)
            self.launch_grid.restype = ct.c_int
            self.grids = {}
            self.prepare_grid_for_length = getattr(self.lib, "kld_prepare_decode_grid_for_length", None)
            if self.prepare_grid_for_length is not None:
                self.prepare_grid_for_length.argtypes = (ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_int))
                self.prepare_grid_for_length.restype = ct.c_int
        self.blocks_per_sm = int(os.environ.get("KLD_BLOCKS_PER_SM", "2"))
        self.trace = None

    def launch_step(self, args, device, stream, length):
        if self.prepare_grid is None:
            return self.launch(ct.byref(args), device, stream, self.blocks_per_sm)
        length_specific = self.prepare_grid_for_length is not None
        packed = length_specific and length >= self.mla.packed_tile_min_length
        key = (device, self.blocks_per_sm, packed)
        blocks = self.grids.get(key)
        if blocks is None:
            count = ct.c_int()
            if length_specific:
                code = self.prepare_grid_for_length(device, self.blocks_per_sm, length, ct.byref(count))
            else:
                code = self.prepare_grid(device, self.blocks_per_sm, ct.byref(count))
            if code:
                return code
            blocks = count.value
            self.grids[key] = blocks
        return self.launch_grid(ct.byref(args), stream, blocks)

    def step(self, x, state):
        if not x.is_contiguous() or any(not s[k].is_contiguous() for s in state[:3] for k in _KEYS):
            raise ValueError("Decode requires contiguous hidden and KDA buffers")
        prepared = [[s[k] for k in _KEYS] for s in state[:3]]
        layers = [layer.pack(src, values, dst) for layer, src, dst, values in
                  zip(self.layers, (x, *self.temporary), self.temporary, prepared)]
        buffers = self.mla.buffers(state[3])
        attention, moe = self.mla.pack(buffers)
        result = torch.empty_like(x)
        args = Arguments(PrefixArgs((Layer * 3)(*layers)), self.temporary[-1].data_ptr(),
                         self.mla.attention_norm.data_ptr(), self.mla.moe_norm.data_ptr(),
                         attention, moe, result.data_ptr(), self.trace)
        stream = torch.cuda.current_stream(x.device)
        length = buffers[0].shape[0]
        code = self.launch_step(args, x.device.index, stream.cuda_stream, length)
        if code:
            raise RuntimeError(f"cooperative four-layer launch: CUDA error {code}")
        storage = buffers[2]
        state[3].update(_kld_cache=storage, c_kv=storage[:length+1,:512],
                        k_rope=storage[:length+1,512:])
        return result, state


def bind_decode(model):
    model.single_launch_decode = Decode(model, os.environ["KLD_FULL_LIBRARY"])

"""R16: R14 math in persistent raw-CUDA decode graphs with cache-node updates.
Every replay consumes fresh hidden/noise inputs and the caller's current K/V.
"""
from __future__ import annotations

from pathlib import Path
import threading
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

HIDDEN, INTERMEDIATE, NUM_Q, NUM_KV, HEAD_DIM, NUM_LAYERS, EPS = 1024, 3072, 16, 8, 128, 4, 1e-6
_ext = None


def _extension():
    """Compile this candidate's CUDA sidecar, with its own module identity."""
    global _ext
    if _ext is None:
        source = Path(__file__).with_name("naive_kernels.cu").read_text(encoding="utf-8")
        _ext = load_inline(
            name="rsi_mqa_r20_graph_node_update_v1", cpp_sources="", cuda_sources=source,
            extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120a", "--expt-relaxed-constexpr"],
            verbose=True,
        )
    return _ext


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        H, I, D = HIDDEN, INTERMEDIATE, HEAD_DIM
        self.input_ln = nn.Parameter(torch.ones(H, dtype=torch.bfloat16))
        self.q_proj = nn.Parameter(torch.empty(NUM_Q*D, H, dtype=torch.bfloat16))
        self.k_proj = nn.Parameter(torch.empty(NUM_KV*D, H, dtype=torch.bfloat16))
        self.v_proj = nn.Parameter(torch.empty(NUM_KV*D, H, dtype=torch.bfloat16))
        self.q_norm = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
        self.o_proj = nn.Parameter(torch.empty(H, NUM_Q*D, dtype=torch.bfloat16))
        self.post_ln = nn.Parameter(torch.ones(H, dtype=torch.bfloat16))
        self.gate_proj = nn.Parameter(torch.empty(I, H, dtype=torch.bfloat16))
        self.up_proj = nn.Parameter(torch.empty(I, H, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(H, I, dtype=torch.bfloat16))
        for p in self.parameters():
            if any(p is w for w in (self.input_ln, self.q_norm, self.k_norm, self.post_ln)):
                continue
            nn.init.normal_(p, std=0.02)


class Model(nn.Module):
    def __init__(self, num_layers=NUM_LAYERS, max_seq=131072):
        super().__init__()
        assert num_layers == NUM_LAYERS
        self.num_layers, self.max_seq = num_layers, max_seq
        self.blocks = nn.ModuleList([Block() for _ in range(num_layers)])
        self._packed_version = None
        self._sequence_graphs = {}
        self._sequence_slots = {}
        self._sequence_path = "eager"

    def _packed(self):
        versions = tuple((p.data_ptr(), p._version, p.device, p.dtype)
                         for b in self.blocks for p in b.parameters())
        if self._packed_version != versions:
            # Destruction of old exec graphs precedes any weight/workspace replacement.
            self._sequence_graphs.clear()
            self._sequence_slots.clear()
            self._packed_version = versions
            weights = []
            for b in self.blocks:
                weights += [b.input_ln, b.q_proj, b.k_proj, b.v_proj, b.q_norm,
                            b.k_norm, b.o_proj, b.post_ln, b.gate_proj, b.up_proj, b.down_proj]
            hdev = self.blocks[0].q_proj.device
            self._ext_w = weights
            f32 = lambda n: torch.empty(n, device=hdev, dtype=torch.float32)
            bf16 = lambda n: torch.empty(n, device=hdev, dtype=torch.bfloat16)
            self._spaces = [
                f32(HIDDEN), bf16(HIDDEN), bf16(HIDDEN),
                f32(HIDDEN), f32(NUM_Q*HEAD_DIM), f32(NUM_KV*HEAD_DIM),
                f32(NUM_KV*HEAD_DIM), f32(NUM_Q*HEAD_DIM), f32(HIDDEN),
                f32(INTERMEDIATE),
                f32(128 * NUM_Q * HEAD_DIM), f32(128 * NUM_Q), f32(128 * NUM_Q),
            ]
            self._down = [b.down_proj for b in self.blocks]
            positions = torch.arange(self.max_seq, device=hdev, dtype=torch.float32)
            phases = torch.arange(64, device=hdev, dtype=torch.float32) / 64.0
            angles = positions[:, None] / (10000.0 ** phases)
            self._cos, self._sin = angles.cos().contiguous(), angles.sin().contiguous()
        return self._ext_w, self._spaces

    def _sequence_key(self, start_pos, n_steps, hidden, slots):
        # Tensor version, allocation, dtype, device, rope/workspace and execution
        # context are immutable graph inputs. Any weight load invalidates them.
        ptrs = tuple((t.data_ptr(), t._version, t.device, t.dtype)
                     for t in (*self._ext_w, *self._spaces, self._cos, self._sin))
        return (self.num_layers, self.max_seq, int(start_pos), int(n_steps),
                ptrs, slots["previous"].data_ptr(), slots["noise"].data_ptr(),
                threading.get_ident(), hidden.device.index,
                torch.cuda.current_stream(hidden.device).cuda_stream)

    def _persistent_slots(self, hidden, start_pos, n_steps):
        key = (self.max_seq, hidden.device.index, threading.get_ident())
        # Two BF16 activations hold layers 1/3; a separate hidden buffer is only
        # copied at graph launch and copied back on return, never used to cache output.
        if key not in self._sequence_slots:
            self._sequence_slots[key] = {
                "previous": hidden.detach().clone(),
                "noise": torch.empty((64, HIDDEN), device=hidden.device, dtype=torch.bfloat16),
            }
        slots = self._sequence_slots[key]
        if slots["noise"].shape[0] < n_steps:
            slots["noise"] = torch.empty((n_steps, HIDDEN), device=hidden.device, dtype=torch.bfloat16)
        slots["previous"].copy_(hidden)
        return slots

    def _run_sequence(self, hidden, k_caches, v_caches, start_pos, n_steps, noises):
        weights, spaces = self._packed()
        if n_steps == 0:
            if not isinstance(start_pos, int) or start_pos < 0 or start_pos >= self.max_seq:
                raise ValueError("start_pos must be within max_seq for decode_steps")
            self._sequence_path = "n0"
            return hidden, k_caches, v_caches
        if not isinstance(n_steps, int) or n_steps < 0 or start_pos < 0 or start_pos + n_steps > self.max_seq:
            raise ValueError("decode range exceeds max_seq or has invalid steps")
        slots = self._persistent_slots(hidden, start_pos, n_steps)
        key = self._sequence_key(start_pos, n_steps, hidden, slots)
        # H2D generation happens in decode_steps; each slot is populated before
        # replay, including reused input addresses and repeated identical graphs.
        slots["noise"][:n_steps].copy_(noises)
        graph = self._sequence_graphs.get(key)
        if graph is None:
            graph = (weights, spaces, self._cos, self._sin,
                     _extension().sequence_create(
                         weights, spaces, slots["previous"], slots["noise"],
                         k_caches, v_caches, self._cos, self._sin,
                         int(start_pos), int(n_steps), int(self.max_seq)))
            self._sequence_graphs[key] = graph
        self._sequence_path = "graph"
        _extension().sequence_update(
            graph[4], k_caches, v_caches, int(start_pos), int(n_steps), int(self.max_seq))
        # Match step()'s caller-visible previous mutation without returning an
        # internal buffer. Old independent caller results stay valid on reuse.
        hidden.copy_(slots["previous"])
        return hidden, k_caches, v_caches


def _hidden_pairs(seed, count, device):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # Parent-equivalent BF16 RNG stream; host-to-device copies remain in decode wall.
    return torch.randn((count, HIDDEN), generator=g, dtype=torch.bfloat16).to(device)


def _empty(model, ctx, device):
    return ([torch.zeros(NUM_KV, model.max_seq, HEAD_DIM, device=device, dtype=torch.bfloat16)
             for _ in range(model.num_layers)], [torch.zeros(NUM_KV, model.max_seq, HEAD_DIM,
                      device=device, dtype=torch.bfloat16) for _ in range(model.num_layers)])


@torch.no_grad()
def prefill(model, ctx_len, seed, device=None):
    """Unchanged R14 default eager step() prefill; always fresh zeroed cache tensors."""
    device = device or model.blocks[0].q_proj.device
    assert ctx_len <= model.max_seq
    model.to(device).eval()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    h = torch.randn(HIDDEN, generator=g, dtype=torch.bfloat16).to(device)
    k, v = _empty(model, ctx_len, device)
    input_sequence = _hidden_pairs(seed+1, ctx_len, device)
    weights, spaces = model._packed()
    ext = _extension()
    for t in range(ctx_len):
        ext.step(weights, spaces, h, input_sequence[t], k, v, model._cos, model._sin, t, model.max_seq)
    return h, k, v


@torch.no_grad()
def decode_steps(model, hidden, k_caches, v_caches, start_pos, n_steps, seed):
    # Preserve the original zero-step observable behavior, including RNG
    # evaluation and shape validation in the extension, without graph creation.
    noises = _hidden_pairs(seed+2, n_steps, hidden.device)
    return model._run_sequence(hidden, k_caches, v_caches, start_pos, n_steps, noises)


@torch.no_grad()
def run(ctx_len, decode_steps, seed, model=None, max_seq=None):
    device = torch.device("cuda:0")
    if model is None:
        model = Model(NUM_LAYERS, max_seq or max(ctx_len+decode_steps, 512))
    if model.max_seq < ctx_len + decode_steps:
        raise ValueError(f"model.max_seq={model.max_seq} too small")
    model.to(device).eval()
    h, k, v = prefill(model, ctx_len, seed, device)
    h, k, v = globals()["decode_steps"](model, h, k, v, ctx_len, decode_steps, seed)
    return {"last_hidden": h.detach(), "ctx_len": ctx_len, "decode_steps": decode_steps}

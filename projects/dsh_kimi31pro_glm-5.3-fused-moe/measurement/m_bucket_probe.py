"""Measure complete MoE forwards while varying only M-bucket alignment.

Development probe: frozen upstream time_variant and cold-L2 on the assigned
GPU6. Records every arm and clock reading; not an official ranking result.
"""
from pathlib import Path
import importlib.util
import json
import sys
import time

import torch
import torch.nn as nn
import pynvml

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, '/kb/bench')
sys.path.insert(0, str(ROOT))
from src.eval.timing import time_variant
import reference

spec = importlib.util.spec_from_file_location('r12_bucket_model', '/kb/work/r12/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)


class BucketModel(sol.Model):
    alignment = 16

    def forward(self, x, expert_ids, expert_weights):
        T, H = x.shape
        K, E, I = self.top_k, self.E, self.I
        if T <= 16:
            return super().forward(x, expert_ids, expert_weights)
        if not self._ready:
            self._prepare()
        flat = expert_ids.reshape(-1)
        counts = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(counts, as_tuple=True)[0]
        counts = counts[active]
        order = torch.argsort(flat)
        a = self.alignment
        m = int(((counts.max() + a - 1) // a * a).item())
        within = torch.arange(m, device=x.device, dtype=torch.int32).unsqueeze(0)
        valid = within < counts[:, None]
        safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
        source_flat = order[offsets[:, None] + safe]
        packed = x.index_select(0, source_flat.reshape(-1) // K).reshape(active.numel(), m, H)
        w1 = self._w1 if active.numel() == E else self._w1[active]
        w2 = self._w2 if active.numel() == E else self._w2[active]
        gu = torch.bmm(packed, w1)
        hidden = torch.empty_like(gu[..., :I])
        sol._ext.swiglu(gu, hidden)
        down = torch.bmm(hidden, w2)
        accum = torch.zeros(T, H, device=x.device, dtype=torch.float32)
        sol._ext.scatter_weighted(down, source_flat.reshape(-1),
                                  expert_weights.reshape(-1), valid.reshape(-1), accum, K)
        sx = x if T % 16 == 0 else nn.functional.pad(x, (0, 0, 0, -T % 16))
        gs = torch.matmul(sx, self._w1s)
        hs = nn.functional.silu(gs[:, :I]) * gs[:, I:]
        shared = torch.matmul(hs, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)


def main():
    token_value = int(sys.argv[1])
    if token_value not in {4096, 8192, 1000}:
        raise ValueError('Only scored mid/large shapes belong to this probe')
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(
        'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36')

    def clocks():
        return [pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)]

    model = BucketModel(*reference.get_init_inputs()).cuda().eval()
    model.load_state_dict(state)
    reference.T = token_value
    torch.manual_seed(2026)
    inputs = [tensor.cuda() for tensor in reference.get_inputs()]
    flat = inputs[1].reshape(-1)
    all_counts = torch.bincount(flat, minlength=256)
    active = torch.nonzero(all_counts, as_tuple=True)[0]
    counts = all_counts[active]
    max_count = int(counts.max().item())
    rows = []
    for align in (16, 8, 32, 64):
        model.alignment = align
        model._ready = False
        with torch.no_grad():
            model(*inputs)
        torch.cuda.synchronize()
        before = time.perf_counter(), clocks()
        ms = time_variant(model, inputs, shape_idx=0, variant=f'm_{align}',
                          iters=15, warmup=10)
        after = time.perf_counter(), clocks()
        row = {
            'T': token_value, 'align': align, 'max_count': max_count,
            'active_experts': active.numel(),
            'actual_bucket': (max_count + align - 1) // align * align,
            'median_ms': float(ms), 'before_after_clocks': [before[1], after[1]],
            'wall_s': after[0] - before[0],
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    out = Path(f'/kb/work/bucket_probe_{token_value}.json')
    out.write_text(json.dumps(rows, indent=2) + '\n')
    print('WROTE', out, flush=True)


if __name__ == '__main__':
    main()

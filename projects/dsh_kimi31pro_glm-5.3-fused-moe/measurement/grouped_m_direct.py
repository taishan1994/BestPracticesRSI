"""Control: retain exact global R12 route ordering before M-grouping.

This removes any ambiguity about local offsets/ties rather than assuming a
small-number WMMA result generalizes. Development A/B only, all routed and
shared expert contributions computed. Never used as the official score alone.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/kb/bench')
import reference
from src.eval.timing import time_variant

spec = importlib.util.spec_from_file_location('R12_unchanged_base', '/kb/work/r12/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)


class Model(sol.Model):
    split = True
    threshold = 32

    def forward(self, x, ids, weights):
        if not self.split:
            return super().forward(x, ids, weights)
        T, H, K, E, I = x.shape[0], self.H, self.top_k, self.E, self.I
        if T<=16 or T>1024:
            return super().forward(x, ids, weights)
        if not self._ready:
            self._prepare()
        flat = ids.reshape(-1)
        counts0 = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(counts0, as_tuple=True)[0]
        counts = counts0[active]
        order = torch.argsort(flat)
        m = int(((counts.max() + 15) // 16 * 16).item())
        within = torch.arange(m, device=x.device, dtype=torch.int32).unsqueeze(0)
        valid_global = within < counts[:, None]
        safe = torch.minimum(within, (counts[:, None] - 1).clamp_min(0))
        offsets = (counts.cumsum(0) - counts).to(torch.int64)
        # The following two structures are exactly the original R12 routing.
        source_global = order[offsets[:, None] + safe]
        packed_global = x.index_select(0, source_global.reshape(-1) // K)
        packed_global = packed_global.reshape(active.numel(), m, H)
        accum = torch.zeros(T, H, dtype=torch.float32, device=x.device)

        selected_for_small = counts <= self.threshold
        for small in (True, False):
            selected = selected_for_small if small else ~selected_for_small
            owner, count = active[selected], counts[selected]
            if owner.numel()==0:
                continue
            width = min(m, self.threshold) if small else m
            packed = packed_global[selected, :width]
            source = source_global[selected, :width].reshape(-1)
            valid = valid_global[selected, :width].reshape(-1)
            w1 = self._w1 if owner.numel()==E else self._w1[owner]
            w2 = self._w2 if owner.numel()==E else self._w2[owner]
            gu = torch.bmm(packed, w1)
            hidden = torch.empty_like(gu[..., :I])
            sol._ext.swiglu(gu, hidden)
            down = torch.bmm(hidden, w2)
            sol._ext.scatter_weighted(down, source, weights.reshape(-1),
                                      valid, accum, K)

        sx = x if T%16==0 else nn.functional.pad(x, (0, 0, 0, -T%16))
        shared_gu = torch.matmul(sx, self._w1s)
        shared_hidden = nn.functional.silu(shared_gu[:, :I]) * shared_gu[:, I:]
        shared = torch.matmul(shared_hidden, self._w2s)
        return (accum + shared[:T]).to(torch.bfloat16)


def main():
    config_input_fn = reference.get_inputs
    reference.T = 512
    torch.manual_seed(2026)
    inputs = [item.cuda() for item in config_input_fn()]
    state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
    base = sol.Model(*reference.get_init_inputs()).cuda().eval()
    base.load_state_dict(state)
    cand = Model(*reference.get_init_inputs()).cuda().eval()
    cand.load_state_dict(state)
    expected = base(*inputs)
    actual = cand(*inputs)
    diff = (expected.float() - actual.float()).abs()
    allowed = .08 + .08 * expected.float().abs()
    print(json.dumps({'bad': int((diff>allowed).sum()), 'max': float(diff.max())}), flush=True)
    for enabled in (False, True):
        cand.split = enabled
        ms = time_variant(cand, inputs, shape_idx=4,
                          variant='split' if enabled else 'global', iters=15, warmup=10)
        print(json.dumps({'split': enabled, 'ms': ms}), flush=True)


if __name__ == '__main__':
    main()

"""Development full-forward evaluation of a per-count M bucket.

Controls split=False uses the original R12 super().forward. split=True keeps
all routed experts and token weights; only the max padding of the smaller
broad count group is reduced. It never caches output or skips shared expert.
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

spec = importlib.util.spec_from_file_location('r12_bucket_probe', '/kb/work/r12/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)


class Model(sol.Model):
    split = True
    threshold = 32

    def forward(self, x, ids, weights):
        if not self.split:
            return super().forward(x, ids, weights)
        T, H = x.shape
        if T<=16 or T>1024:
            return super().forward(x, ids, weights)
        if not self._ready:
            self._prepare()
        K, E, I = self.top_k, self.E, self.I
        flat = ids.reshape(-1)
        histogram = torch.bincount(flat, minlength=E).to(torch.int32)
        active = torch.nonzero(histogram, as_tuple=True)[0]
        counts = histogram[active]
        order = torch.argsort(flat)
        accum = torch.zeros(T, H, dtype=torch.float32, device=x.device)

        def group(owner, count, width):
            within = torch.arange(width, device=x.device, dtype=torch.int32).unsqueeze(0)
            valid = within < count[:, None]
            safe = torch.minimum(within, (count[:, None] - 1).clamp_min(0))
            offsets = (count.cumsum(0) - count).to(torch.int64)
            source_flat = order[offsets[:, None] + safe]
            n = owner.numel()
            packed = x.index_select(0, source_flat.reshape(-1)//K).reshape(n, width, H)
            w1 = self._w1 if n==E else self._w1[owner]
            w2 = self._w2 if n==E else self._w2[owner]
            gu = torch.bmm(packed, w1)
            hidden = torch.empty_like(gu[..., :I])
            sol._ext.swiglu(gu, hidden)
            down = torch.bmm(hidden, w2)

            sol._ext.scatter_weighted(down, source_flat.reshape(-1),
                                      weights.reshape(-1), valid.reshape(-1), accum, K)

        low = counts <= self.threshold
        for _name, selector in [('small', low), ('other', ~low)]:
            owner, count = active[selector], counts[selector]
            if owner.numel()==0:
                continue
            if _name =='small':
                width = self.threshold
            else:
                width = int(((count.max()+15)//16*16).item())
            group(owner, count, width)
        sx = x if T%16==0 else nn.functional.pad(x, (0,0,0,-T%16))
        gu = torch.matmul(sx, self._w1s)
        hidden = nn.functional.silu(gu[:, :I]) * gu[:, I:]
        shared = torch.matmul(hidden, self._w2s)
        return (accum+shared[:T]).to(torch.bfloat16)


def main():
    reference.T = 512
    torch.manual_seed(2026)
    inputs = [v.cuda() for v in reference.get_inputs()]
    state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)

    base = sol.Model(*reference.get_init_inputs()).cuda().eval()
    base.load_state_dict(state)
    cand = Model(*reference.get_init_inputs()).cuda().eval()
    cand.load_state_dict(state)
    actual = cand(*inputs)
    expected = base(*inputs)
    diff = (expected.float() - actual.float()).abs()
    allowed = .08 + .08 * expected.float().abs()
    print({'bad': int((diff>allowed).sum()), 'max_abs': diff.max().item()}, flush=True)
    for enabled in (False, True):
        cand.split = enabled
        elapsed = time_variant(cand, inputs, shape_idx=4,
                               variant='split' if enabled else 'global', iters=15, warmup=10)
        print(json.dumps({'split': enabled, 'ms': elapsed}), flush=True)


if __name__ == '__main__':
    main()
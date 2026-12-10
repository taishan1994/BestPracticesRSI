"""Paired local screen for indexed expert projection on the two MoE shapes."""
import json
from statistics import median
from types import SimpleNamespace

import torch

from indexed_moe import indexed_expert_gemv


def time_ms(fn, samples=30):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    times = []
    for _ in range(samples):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return median(times)


def check(k, n, batched, generator):
    def random(shape, top):
        return torch.randint(top, shape, generator=generator, device="cuda")

    ids = torch.tensor([4, 7, 19, 2, 51, 3, 39, 12], device="cuda")
    w = SimpleNamespace(in_f=k, out_f=n, group=128,
                        w_q=random((64, k // 2, n), 256).to(torch.uint8),
                        scales=(random((64, k // 128, n), 64) + 1).to(torch.bfloat16) / 2048,
                        zeros=random((64, k // 128, n), 16).to(torch.bfloat16))

    def gathered():
        packed = w.w_q[ids]
        q = torch.empty((len(ids), k, n), dtype=torch.uint8, device="cuda")
        q[:, 0::2] = packed & 15
        q[:, 1::2] = packed >> 4
        dequant = ((q.to(torch.bfloat16) - w.zeros[ids].repeat_interleave(128, dim=1))
                   * w.scales[ids].repeat_interleave(128, dim=1))
        return torch.einsum("rk,rkn->rn" if batched else "k,rkn->rn", x, dequant)

    x = torch.randn((len(ids), k) if batched else (k,), dtype=torch.bfloat16,
                    device="cuda", generator=generator)
    candidate = lambda: indexed_expert_gemv(x, w, ids)
    actual, expected = candidate().float(), gathered().float()
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=1).min().item()
    if not torch.isfinite(actual).all() or cosine < 0.9999:
        raise RuntimeError(f"Mismatch in {k}x{n} projection: {cosine}")
    return dict(k=k, n=n, min_cosine=cosine,
                baseline_ms=time_ms(gathered), candidate_ms=time_ms(candidate))


if __name__ == "__main__":
    rng = torch.Generator(device="cuda").manual_seed(20261210)
    print(json.dumps([check(2304, 1024, False, rng), check(1024, 2304, True, rng)], indent=2))

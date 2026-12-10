"""Compare split latent attention against the dense absorbed attention."""
import json
from statistics import median

import torch

from split_latent_attention import split_latent_attention


def time_ms(fn):
    fn()
    times = []
    for _ in range(6):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 20)
    return median(times)


def run(length, amplified):
    gen = torch.Generator(device="cuda").manual_seed(27)
    q = torch.randn((32, 512), device="cuda", generator=gen) * 0.1
    qr = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
    cache = torch.randn((length, 512), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
    rope = torch.randn((length, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
    if amplified:
        cache[:64] *= 60
        rope[:64] *= 60
    scale = 192 ** -0.5

    def reference():
        logits = (cache.float() @ q.T + rope.float() @ qr.float().T) * scale
        prob = torch.softmax(logits, dim=0).to(torch.bfloat16).float()
        return prob.T @ cache.float()

    def candidate():
        return split_latent_attention(q, qr, cache, rope, scale)

    actual = candidate()
    cosine = torch.nn.functional.cosine_similarity(reference(), actual, dim=-1).min().item()
    if not torch.isfinite(actual).all() or cosine < 0.995:
        raise ValueError((length, amplified, cosine))
    return dict(length=length, amplified=amplified, min_cosine=cosine,
                reference_ms=time_ms(reference), candidate_ms=time_ms(candidate))


if __name__ == "__main__":
    print(json.dumps([run(n, amplified) for n in (2049, 8193, 16385)
                      for amplified in (False, True)], indent=2))

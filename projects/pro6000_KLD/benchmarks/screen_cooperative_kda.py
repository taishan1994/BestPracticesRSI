"""Check and time a single KDA layer against the pinned benchmark oracle."""
import argparse
import json
from statistics import median

import torch

from cooperative_kda import CooperativeKDA
import reference


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


def verify(layer, native, cfg, scratch):
    rows = []
    for seed in (0, 1, 2, 27, 64, 76):
        oracle = reference.init_state(cfg, 2048, seed)[0]
        candidate = reference.init_state(cfg, 2048, seed)[0]
        values = []
        for i in range(16):
            # Each layer sees activations from upstream, not its own recurrent output.
            x = reference.init_token(cfg, 110 * seed + i)
            expected = layer.step(x, oracle)
            actual = native.step(x, candidate, scratch)
            if not torch.isfinite(actual).all():
                raise ValueError("KDA returned a nonfinite activation")
            metrics = {"hidden": cosine(expected, actual),
                       "state": cosine(oracle["S"], candidate["S"]),
                       "window": min(cosine(oracle[k], candidate[k]) for k in ("cq", "ck", "cv"))}
            if min(metrics.values()) < 0.98:
                raise ValueError((seed, i, metrics))
            values.append(metrics)
        rows.append({"seed": seed, "steps": len(values),
                     "minimum_cosine": {k: min(row[k] for row in values) for k in values[0]}})
    return rows


def timing(fn, cfg):
    # Reuse initialized storage across each run and time the entire layer invocation.
    inp = reference.init_token(cfg, 7)
    intervals = []
    for step in range(6):
        state = reference.init_state(cfg, 2048, 7)[0]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            fn(inp, state)
        end.record()
        end.synchronize()
        if step:
            intervals.append(start.elapsed_time(end) / 100)
    return median(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    args = parser.parse_args()
    cfg = reference.Config()
    layer = reference.KDA(cfg)
    rng = torch.Generator().manual_seed(1234)
    for mod in layer.modules():
        if isinstance(mod, reference.QuantLinear):
            mod.init_random(rng)
    torch.nn.init.normal_(layer.beta_proj.weight, 0.0, 0.02, generator=rng)
    torch.nn.init.normal_(layer.conv_w, 0.0, 0.1, generator=rng)
    layer = layer.cuda().eval()
    native = CooperativeKDA(layer, args.library)
    scratch = native.allocate()
    with torch.no_grad():
        checks = verify(layer, native, cfg, scratch)
        print(json.dumps({"correctness": checks, "medians_ms": {
            "reference": timing(layer.step, cfg),
            "cooperative": timing(lambda x, state: native.step(x, state, scratch), cfg),
        }}, indent=2))


if __name__ == "__main__":
    main()

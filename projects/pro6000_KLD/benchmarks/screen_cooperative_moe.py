"""Validate outputs and router identities for the cooperative MoE prototype."""
import argparse
import json
from statistics import median

import torch

from cooperative_moe import CooperativeMoE
import reference


def time_ms(fn, x):
    results = []
    for step in range(6):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn(x)
        end.record()
        end.synchronize()
        if step:
            results.append(start.elapsed_time(end) / 20)
    return median(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--compare-affine", action="store_true")
    args = parser.parse_args()
    cfg = reference.Config()
    layer = reference.MoE(cfg)
    rng = torch.Generator().manual_seed(1234)
    for mod in layer.modules():
        if isinstance(mod, reference.QuantExperts):
            mod.init_random(rng)
    torch.nn.init.normal_(layer.router.weight, 0.0, 0.02, generator=rng)
    layer = layer.cuda().eval()
    native = CooperativeMoE(layer, args.library)
    scratch = native.allocate()
    direct_launch = native.launch
    affine_launch = native.get_launcher(True) if args.compare_affine else None
    checks = []
    with torch.no_grad():
        for seed in (0, 1, 2, 27, 64, 76, 7, 13, 29, 41, 97, 127):
            x = reference.init_token(cfg, seed)
            expected = layer.step(x)
            actual = native.step(x, scratch)
            router = layer.router(x)
            _, ids = torch.topk(router, cfg.n_active)
            sorted_candidate = sorted(scratch[0][:-1].tolist())
            sorted_oracle = sorted(ids.tolist())
            cosine = torch.nn.functional.cosine_similarity(expected.float(), actual.float(), dim=0).item()
            checks.append({"seed": seed, "cosine": cosine, "same_route": sorted_candidate == sorted_oracle})
            if not torch.isfinite(actual).all() or cosine < 0.98:
                print(json.dumps({"correctness": checks}))
                raise RuntimeError("cooperative MoE output disagrees")
            if affine_launch is not None:
                native.launch = affine_launch
                affine = native.step(x, scratch)
                native.launch = direct_launch
                affine_cosine = torch.nn.functional.cosine_similarity(expected.float(), affine.float(), dim=0)
                checks[-1]["affine_cosine"] = affine_cosine.item()
                if not torch.isfinite(affine).all() or affine_cosine < 0.98:
                    print(json.dumps({"correctness": checks}))
                    raise RuntimeError("affine MoE output disagrees")
        times = {
            "reference": time_ms(layer.step, x),
            "cooperative": time_ms(lambda inp: native.step(inp, scratch), x),
        }
        if affine_launch is not None:
            native.launch = affine_launch
            times["affine"] = time_ms(lambda inp: native.step(inp, scratch), x)
        print(json.dumps({"correctness": checks, "median_ms": times}, indent=2))


if __name__ == "__main__":
    main()

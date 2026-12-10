"""Diagnostic layer timings for the local four-layer candidate."""
import argparse
from collections import defaultdict
import json
from statistics import median
import time

import torch
import reference
import solution


def profile(context):
    shape = {"context_len": context, "n_experts": 64}
    cfg = reference.build_config(shape)
    oracle = reference.Model(cfg).to("cuda").eval()
    model = solution.Model(cfg).to("cuda").eval()
    model.load_state_dict(oracle.state_dict(), strict=True)
    del oracle
    cpu = defaultdict(list)
    gpu = defaultdict(list)
    pending = []

    def wrap(name, layer):
        original = layer.step

        def step(*args):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            t0 = time.perf_counter()
            result = original(*args)
            cpu[name].append((time.perf_counter() - t0) * 1000)
            end.record()
            pending.append((name, start, end))
            return result

        layer.step = step

    with torch.no_grad():
        model.step(reference.init_token(cfg, 7), reference.init_state(cfg, context, 7))
        torch.cuda.synchronize()
        for index, layer in enumerate(model.blocks):
            wrap(f"{index}-{layer.kind}-attention", layer.attn)
            wrap(f"{index}-{layer.kind}-moe", layer.moe)
        for seed in (17, 19, 23):
            x = reference.init_token(cfg, seed)
            s = reference.init_state(cfg, context, seed)
            for _ in range(3):
                x, s = model.step(x, s)
        torch.cuda.synchronize()
    for name, start, end in pending:
        gpu[name].append(start.elapsed_time(end))
    return {name: {"median_gpu_interval_ms": median(values),
                   "median_host_submit_ms": median(cpu[name]), "samples": len(values)}
            for name, values in gpu.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, choices=(2048, 8192, 16384), default=8192)
    args = parser.parse_args()
    print(json.dumps({"context": args.context, "ranges": profile(args.context)}, indent=2))

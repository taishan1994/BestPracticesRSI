"""Compare the measured HC combine-and-normalize launch shapes on one GPU."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median

import torch


def load_ops(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_case(rows, shared):
    dtype = torch.bfloat16
    residual = torch.randn(rows, 8192, device="cuda", dtype=dtype)
    block = torch.randn(rows, 2048, device="cuda", dtype=dtype)
    norm = torch.randn(8192 if shared else 2048, device="cuda", dtype=dtype) / 4
    if shared:
        shared_value = torch.randn_like(block)
        gate = torch.randn(rows, 1, device="cuda", dtype=dtype)
        injection = torch.randn(rows, 4, device="cuda", dtype=dtype)
        return residual, block, norm, shared_value, gate, injection
    return residual, block, norm, None, None, None


def run_case(modules, rows, gated):
    residual, block, norm, shared, gate, injection = make_case(rows, gated)
    outputs = [
        block if shared is None else module.GatedSharedMoEOutput(block, shared, gate)
        for module in modules
    ]

    def call(index):
        return modules[index].hc_combine_norm(
            residual, outputs[index], injection, norm, 1e-6, 4
        )

    reference, candidate = call(0), call(1)
    torch.testing.assert_close(reference[0], candidate[0], rtol=0, atol=0)
    torch.testing.assert_close(reference[1], candidate[1], rtol=1 / 128, atol=1e-3)
    difference = float((reference[1].float() - candidate[1].float()).abs().max())
    del reference, candidate
    for _ in range(4):
        call(0)
        call(1)
    torch.cuda.synchronize()

    events = [[], []]
    for iteration in range(30):
        order = (0, 1) if iteration % 2 == 0 else (1, 0)
        for index in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            call(index)
            end.record()
            events[index].append((start, end))
    torch.cuda.synchronize()
    old, new = [median(a.elapsed_time(b) for a, b in timed) for timed in events]
    return {"rows": rows, "gated_shared_expert": gated,
            "reference_median_ms": old, "candidate_median_ms": new,
            "kernel_time_change_pct": (new / old - 1) * 100,
            "max_normalized_abs_difference": difference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one assigned GPU")
    torch.manual_seed(1001)
    modules = [load_ops(name, args.root / (name + ".py")) for name in ("original", "candidate")]
    with torch.inference_mode():
        results = [run_case(modules, rows, gated)
                   for rows in (64, 8192, 16384) for gated in (False, True)]
    report = {"gpu": torch.cuda.get_device_name(0), "cases": results}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

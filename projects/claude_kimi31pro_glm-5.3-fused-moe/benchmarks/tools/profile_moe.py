#!/usr/bin/env python3
"""Profile frozen candidate phases on physical GPU6; not an alternative benchmark."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
import torch  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def telemetry():
    result = subprocess.run([
        "nvidia-smi", "-i", "6", "--format=csv,noheader,nounits",
        "--query-gpu=uuid,clocks.sm,clocks.mem,clocks_event_reasons.active,"
        "temperature.gpu,power.draw,utilization.gpu,memory.used"
    ], check=True, text=True, capture_output=True)
    values = result.stdout.strip().split(", ")
    return {"uuid": values[0], "sm_mhz": int(values[1]),
            "mem_mhz": int(values[2]), "reasons": values[3],
            "temperature_c": int(values[4]), "power_w": float(values[5]),
            "utilization_percent": int(values[6]), "memory_used_mib": int(values[7])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", type=int, nargs="+", default=[1, 512])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build.mkdir(parents=True, exist_ok=True)
    os.environ["KERNELBENCH_BUILD_DIR"] = str(args.build.resolve())
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    bench_root = args.problem.resolve().parents[1]
    sys.path.insert(0, str(bench_root))
    from src.eval.timing import _l2_flush
    reference = load_module("profile_reference", args.problem / "reference.py")
    reference.T = 512
    init_args = reference.get_init_inputs()
    solution = load_module("profile_solution", args.problem / "solution.py")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != UUID.removeprefix("GPU-"):
        raise RuntimeError("The physical GPU6 UUID mask did not select the expected CUDA device")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = solution.Model(*init_args).cuda().eval()
    cases = []
    with torch.no_grad():
        for t in args.shapes:
            reference.T = t
            torch.manual_seed(42)
            inputs = [value.cuda() for value in reference.get_inputs()]
            for _ in range(args.warmup):
                model(*inputs)
            torch.cuda.synchronize()
            cases.append((t, inputs))
        # Use `nsys --capture-range=cudaProfilerApi` to exclude initialization
        # and warmup. No additional GPU-side instrumentation is inserted.
        torch.cuda.profiler.start()
        before = telemetry()
        for t, inputs in cases:
            for iteration in range(args.iterations):
                torch.cuda.nvtx.range_push(f"profile_T{t}_iteration{iteration}")
                _l2_flush()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"forward_T{t}")
                model(*inputs)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_pop()
        after = telemetry()
        torch.cuda.profiler.stop()
    report = {"kind": "diagnostic_profile", "device_uuid": UUID,
              "device": torch.cuda.get_device_name(0),
              "problem": str(args.problem.resolve()), "init_args": init_args,
              "warmup": args.warmup, "profiled_iterations": args.iterations,
              "seed": 42, "shapes": args.shapes,
              "protocol": "Original timing helpers are not modified; no score is computed. "
                          f"{args.iterations} profiled iterations with L2 flush and "
                          "per-call synchronize; profiling overhead prevents score inference.",
              "before": before, "after": after,
              "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

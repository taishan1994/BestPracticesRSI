"""Measure per-variant outputs and timed medians using the unmodified frozen
functions plus NVML clock rejection. Import this from a runner, not from a
published solution. `solution` is supplied by run_candidate.py for benchmark.
"""
import argparse
import importlib.util
from pathlib import Path
import json
import statistics
import sys

import torch

PROBLEM = Path("/kb/bench/problems-rtxpro6000/01_glm52_fused_moe")
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(PROBLEM.parent.parent))
import reference
import shapes
from src.eval.timing import time_fn

DOCKER_UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"


def importer(path):
    spec = importlib.util.spec_from_file_location("candidate_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sol = importer(args.candidate)
    import pynvml
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByUUID(DOCKER_UUID)
    results = []
    for i, shape in enumerate(shapes.SHAPES):
        reference.T = shape["T"]
        ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
        model = sol.Model(*reference.get_init_inputs()).cuda().eval()
        model.load_state_dict(ref.state_dict())
        torch.manual_seed(2026)
        inputs = [t.cuda() for t in reference.get_inputs()]
        before = (pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM),
                  pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_MEM))
        ms = time_fn(model, inputs, iters=args.iters, warmup=args.warmup)
        after = (pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM),
                 pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_MEM))
        flops = shape["T"] * (shape["n_shared"] + shape["top_k"]) * (4 * shape["H"] * shape["I"] + 2 * shape["I"] * shape["H"])
        sample = dict(shape=i, T=shape["T"], ms=ms, tflops=flops / ms / 1e9,
                      fraction=flops / ms / 1e9 / 500, clocks=[before, after])
        print(json.dumps(sample), flush=True)
        results.append(sample)
        del model, ref, inputs
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

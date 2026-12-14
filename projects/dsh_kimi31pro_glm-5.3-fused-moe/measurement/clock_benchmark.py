"""Frozen time_fn with per-trial clock checks and raw timing arrays.

This wraps the original upstream `src.eval.timing.time_fn` only in a separate
checkpoint prior to timing, so the timed calls themselves (warmup, L2 flush,
CUDA event semantics, shape and aggregation) are unchanged.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import torch

PROBLEM = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(PROBLEM.parent.parent))
import reference
from src.eval.timing import time_fn
import pynvml


def module_loader(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--iters', type=int, default=15)
    parser.add_argument('--clock-sm', type=int, default=2422)
    parser.add_argument('--clock-mem', type=int, default=12481)
    parser.add_argument('--attempts', type=int, default=40)
    parser.add_argument('--uuid', default='GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36')
    args = parser.parse_args()
    candidate = module_loader(args.candidate, 'measured_solution')
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByUUID(args.uuid)
    records = []
    for index, shape in enumerate(reference_shapes()):
        reference.T = shape['T']
        ref_cpu = reference.Model(*reference.get_init_inputs())
        ref = ref_cpu.cuda().eval()
        del ref_cpu
        model = candidate.Model(*reference.get_init_inputs()).cuda().eval()
        model.load_state_dict(ref.state_dict())
        torch.manual_seed(2026)
        inputs = [v.cuda() for v in reference.get_inputs()]
        for _ in range(10):
            with torch.no_grad():
                model(*inputs)
        torch.cuda.synchronize()
        samples = []
        for attempt in range(args.attempts):
            before = [pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM),
                      pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_MEM)]
            ms = time_fn(model, inputs, iters=args.iters, warmup=10)
            after = [pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM),
                     pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_MEM)]
            item = {'ms': ms, 'before': before, 'after': after, 'attempt': attempt}
            print(json.dumps({'shape': index, **item}), flush=True)
            if before == after == [args.clock_sm, args.clock_mem]:
                samples.append(item)
                if len(samples) >= 3:
                    break
            time.sleep(1)
        if len(samples) < 3:
            print(f'INSUFFICIENT clock-consistent samples for shape={index}, have {len(samples)}', flush=True)
        flop = shape['T'] * (shape['n_shared'] + shape['top_k']) * (4 * shape['H'] * shape['I'] + 2 * shape['I'] * shape['H'])
        records.append({'T': shape['T'], 'samples': samples,
                        'fraction': [(flop / s['ms'] / 1e9) / 500 for s in samples]})
        del ref, model, inputs
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(records, indent=2))


def reference_shapes():
    import shapes
    return shapes.SHAPES


if __name__ == '__main__':
    main()

"""Paired candidate timing with real-clock rejection.

Development A/B. Both implementations run in this same process, against the
same frozen state and inputs. Only samples where both arms start/end with the
same nonzero SM and memory frequency are eligible for pairwise gain. This tool
is not the official leaderboard grader and never asserts locked clocks.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import pynvml

ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent.parent))
import reference
from src.eval.timing import time_fn

UUID = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    model = module.Model(*reference.get_init_inputs()).cuda().eval()
    model.load_state_dict(state)
    return model


def clocks(handle):
    return [pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
            pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)]


def timed(model, inputs, handle):
    before = clocks(handle)
    start = time.perf_counter()
    ms = time_fn(model, inputs, iters=15, entry_warmup=10) if False else time_fn(model, inputs, iters=15, warmup=10)
    after = clocks(handle)
    return {'ms': ms, 'before': before, 'after': after,
            'wall_s': time.perf_counter() - start}


parser = argparse.ArgumentParser()
parser.add_argument('baseline', type=Path)
parser.add_argument('candidate', type=Path)
parser.add_argument('state', type=Path)
parser.add_argument('--tokens', default='1,512,1000,4096,4127,8192')
parser.add_argument('--repeats', type=int, default=3)
parser.add_argument('--max-attempts', type=int, default=20)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

state = torch.load(args.state, map_location='cuda', weights_only=True)
state_hash = hashlib.sha256(args.state.read_bytes()).hexdigest()
models = [load(args.baseline, 'pair_baseline'), load(args.candidate, 'pair_candidate')]
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByUUID(UUID)

report = {'clock_policy': 'Both arms start and end at the same SM/memory MHz; no locked-clock claim',
          'time_fn': 'frozen upstream median of 15 CUDA-event samples, warmup 10 plus L2 flush',
          'baseline': str(args.baseline), 'candidate': str(args.candidate),
          'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
          'candidate_sha256': hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
          'state_sha256': state_hash, 'shapes': []}
for T in [int(t) for t in args.tokens.split(',')]:
    reference.T = T
    torch.manual_seed(2026)
    inputs = [t.cuda() for t in reference.get_inputs()]
    accepted = []
    rejected = []
    for attempt in range(args.max_attempts):
        order = [0, 1] if attempt % 2 == 0 else [1, 0]
        arms = {index: timed(models[index], inputs, handle) for index in order}
        if arms[0]['before'] == arms[0]['after'] == arms[1]['before'] == arms[1]['after']:
            accepted.append({'attempt': attempt, 'A': arms[0], 'B': arms[1]})
            if len(accepted) >= args.repeats:
                break
        else:
            rejected.append({'attempt': attempt, 'A': arms[0], 'B': arms[1]})
        time.sleep(0.2)
    for pair in accepted:
        ratio = pair['A']['ms'] / pair['B']['ms']
        print(f"T={T} attempt={pair['attempt']} A_ms={pair['A']['ms']:.6f} B_ms={pair['B']['ms']:.6f} A_over_B={ratio:.5f} clocks={pair['A']['before']}", flush=True)
    print(f'T={T} accepted={len(accepted)} rejected={len(rejected)}', flush=True)
    record = {'T': T, 'rejected': rejected, 'accepted': accepted,
              'passes_clock_gate': len(accepted) >= args.repeats}
    for index, name in [(0, 'A'), (1, 'B')]:
        samples = [p[name]['ms'] for p in accepted]
        flops = T * 9 * 50331648
        record[name] = {'median_ms': statistics.median(samples) if samples else None,
                        'fraction': flops / statistics.median(samples) / 1e9 / 500 if samples else None}
    report['shapes'].append(record)
args.output.write_text(json.dumps(report, indent=2))
print('WROTE', args.output, flush=True)

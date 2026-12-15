"""Parse the untouched original six-shape outputs into an auditable result."""
from pathlib import Path
import hashlib, json, math, re

project = Path(__file__).resolve().parents[1]
run = Path(__file__).resolve().parent

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def event_ms(text):
    values = {}
    for line in text.splitlines():
        if 'benchmark_event event=variant_end ' not in line:
            continue
        i = int(re.search(r'\bshape=(\d+)\b', line).group(1))
        values[i] = float(re.search(r'\bms=([\d.]+)', line).group(1))
    return values

text = (run / 'official/benchmark.log').read_text()
parent_text = (project / 'runs/c50_shared_overlap/official/benchmark.log').read_text()
latency = event_ms(text)
parent = event_ms(parent_text)
peak = {int(m[0]): float(m[1]) for m in re.findall(r'shape=(\d+) solution_peak_fraction=([\d.]+)', text)}
assert set(latency) == set(parent) == set(peak) == set(range(6))
assert (run / 'official/check.log').read_text().strip().endswith('PASS')
assert text.strip().endswith('RESULT: OK')
source_sha = sha256(run / 'variant.cu')
assert source_sha == sha256(project / 'benchmarks/problems-rtxpro6000/00_invalid')
PY'

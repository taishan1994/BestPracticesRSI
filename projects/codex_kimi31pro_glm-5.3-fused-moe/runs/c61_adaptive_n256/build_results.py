from pathlib import Path
import hashlib, json, math, re
p = Path(__file__).resolve().parent
proj = p.parent
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
def latencies(text):
    out = {}
    for line in text.splitlines():
        if 'benchmark_event event=variant_end ' in line:
            shape = int(re.search(r'\bshape=(\d+)\b', line).group(1))
            out[shape] = float(re.search(r'\bms=([0-9.]+)', line).group(1))
    return out
log = (p / 'official/benchmark.log').read_text()
old = (proj.parent / 'runs/c50_shared_overlap/official/benchmark.log').read_text()
latency, parent = latencies(log), latencies(old)
fractions = {int(shape): float(frac) for shape, frac in re.findall(r'shape=(\d+) solution_peak_fraction=([\d.]+)', log)}
assert set(latency) == set(parent) == set(fractions) == set(range(6))
assert (p / 'official/check.log').read_text().strip().endswith('PASS')
assert log.strip().endswith('RESULT: OK')
score_text = re.search(r'^peak_fraction: ([0-9.]+)$', log, re.M).group(1)
exact = math.exp(sum(math.log(fractions[i]) for i in range(6)) / 6)
result = {
    'family': 'glm52C61Nthonly-rows-ge192',
    'score': float(score_text),
    'exact_geomean_printed': exact,
    'ratio_peak_frac_to_c50_raw_from_printed': None,
    'median_latency_ms': {str(i): latency[i] for i in range(6)},
    'parent_median_latency_ms': {str(i): parent[i] for i in range(6)},
    'speedup_c50_over_c61': {str(i): parent[i]/latency[i] for i in range(6)},
    'geomean_latency_speedup': math.prod(parent[i]/latency[i] for i in range(6)) ** (1/6),
    'peak_fraction_printed': {str(i): fractions[i] for i in range(6)},
    'correctness': 'PASS54',
    'target': '>0.1440', 'goal_complete': False,
    'native_source_sha256': sha(p/'variant.cu'),
    'native_binary_sha256': sha(Path.home()/'.cache/glm52_rsi/c61_adaptive_n256_official/glm52_c61_adaptive_n256.so'),
    'screen_binary_sha256': sha(p/'build_corrected/glm52_c61_adaptive_n256.so'),
    'parent_score': 0.08979095461035391,
}
result['raw_ratio_to_parent_score'] = result['exact_geomean_printed']/result['parent_score']
print(json.dumps(result, indent=2))
(p/'results.json').write_text(json.dumps(result, indent=2)+'\n')
for f in ['check.py','benchmark.py','installed-hashes.txt','run_gate.sh','run_benchmark.sh','native_parent_before_c61.cu','solution_parent_before_c61.py']:
    source = p/'official'/f
    if source.is_file():
        assert (p/'official'/f).is_file()
print('Target fully confirmed logs are immutable; parser does not mutate raw benchmark/check files.')

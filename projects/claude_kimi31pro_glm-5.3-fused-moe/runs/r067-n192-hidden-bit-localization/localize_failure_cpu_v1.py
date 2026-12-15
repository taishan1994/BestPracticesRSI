"""Localize R066's saved W1 failure by channel residue; CPU only."""
from pathlib import Path
import hashlib
import json
import torch

run = Path(__file__).resolve().parent
project = run.parents[1]
saved = project / 'runs/r066-n192-direct-so-stage-capture'
control = project / 'runs/r063-c010-memcheck-staging-control'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = json.loads((saved / 'evidence-manifest-v1.json').read_text())
assert sha(saved / 'stage-comparison-cpu-v2.json') == manifest['files']['stage-comparison-cpu-v2.json']['sha256']
assert sha(saved / 'diagnostic-result-v1.json') == manifest['files']['diagnostic-result-v1.json']['sha256']

def bits(path):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint16).view(torch.bfloat16).reshape(9, 2048)

a, b = bits(saved / 'w1_hidden-bf16-bits-v1.bin'), bits(control / 'w1_hidden-bf16-bits-v2.bin')
finite = torch.isfinite(a)
assert int(finite.sum()) == 18314
assert int(torch.isnan(a).sum()) == 58 and int(torch.isinf(a).sum()) == 60
extreme = finite & (a.double().abs() > 1e30)
assert int(extreme.sum()) == 247
same = a.view(torch.uint16) == b.view(torch.uint16)
columns = torch.arange(2048)

def summarize(column_class, blocks):
    return [{
        'class': index,
        'width': int((column_class == index).sum()),
        'nan': int(torch.isnan(a[:, column_class == index]).sum()),
        'inf': int(torch.isinf(a[:, column_class == index]).sum()),
        'extreme_finite_abs_gt_1e30': int(extreme[:, column_class == index].sum()),
        'finite_abs_lte_12_5': int((finite & (a.double().abs() <= 12.5))[:, column_class == index].sum()),
        'same_c010_bit_count': int(same[:, column_class == index].sum()),
    } for index in range(blocks)]

residues = {f'modulo_{n}': summarize(columns % n, n) for n in [8, 16, 64, 128]}
m128_tiles = []
for tile in range(16):
    block = slice(tile * 128, (tile + 1) * 128)
    for half in range(2):
        channels = slice(tile * 128 + half * 64, tile * 128 + (half + 1) * 64)
        m128_tiles.append({
            'm128_tile': tile, 'within_tile_half64': half,
            'nan': int(torch.isnan(a[:, channels]).sum()),
            'inf': int(torch.isinf(a[:, channels]).sum()),
            'extreme_finite_abs_gt_1e30': int(extreme[:, channels].sum()),
            'finite_abs_lte_12_5': int((finite & (a.double().abs() <= 12.5))[:, channels].sum()),
        })

# A small subset with C010-scale finite magnitude avoids drowning the scale in large outliers.
near_scale = finite & (a.double().abs() <= 12.5)
deltas = (a.double() - b.double()).abs()
assert bool((near_scale == (near_scale & torch.isfinite(deltas))).all())
nz = near_scale & (deltas != 0)
report = {
    'kind': 'r067_cpu_only_n192_hidden_channel_localization',
    'prior_run_manifest_sha256': sha(saved / 'evidence-manifest-v1.json'),
    'raw_w1_sha256': sha(saved / 'w1_hidden-bf16-bits-v1.bin'),
    'cuda_initialized_during_cpu_analysis': bool(torch.cuda.is_initialized()),
    'additional_gpu_forward_count': 0, 'timing_samples': 0,
    'residues': residues, 'm128_tiles': m128_tiles,
    'c010_bit_equality_is_not_an_exact_w1_correctness_oracle': True,
    'near_scale_finite_elements': int(near_scale.sum()),
    'near_scale_c010_bitwise_different': int(nz.sum()),
    'near_scale_fp64_median_abs_delta_from_c010': float(deltas[near_scale].median()),
    'near_scale_fp64_p90_abs_delta_from_c010': float(torch.quantile(deltas[near_scale], 0.9)),
    'near_scale_fp64_max_abs_delta_from_c010': float(deltas[near_scale].max()),
    'source_or_object_modified': False, 'root_cause_proven': False,
}
assert not report['cuda_initialized_during_cpu_analysis']
out = run / 'channel-localization-v1.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print(json.dumps(report, indent=2, allow_nan=False))

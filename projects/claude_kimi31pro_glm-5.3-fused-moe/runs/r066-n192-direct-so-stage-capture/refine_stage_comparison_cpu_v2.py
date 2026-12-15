"""Refine saved R066 W1 statistics in FP64; do not initialize CUDA or forward."""
from pathlib import Path
import hashlib
import json
import math
import torch

run = Path(__file__).resolve().parent
control = run.parents[1] / 'runs/r063-c010-memcheck-staging-control'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert (run / 'stage-comparison-cpu-v1.json').exists()
assert sha(run / 'gathered_x-bf16-bits-v1.bin') == sha(control / 'gathered_x-bf16-bits-v2.bin')
assert sha(run / 'reference-output-bf16-bits-v1.bin') == sha(control / 'reference-output-bf16-bits-v2.bin')

def load_bits(path, rows, columns):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint16).view(torch.bfloat16).reshape(rows, columns)

n192 = load_bits(run / 'w1_hidden-bf16-bits-v1.bin', 9, 2048)
c010 = load_bits(control / 'w1_hidden-bf16-bits-v2.bin', 9, 2048)
finite = torch.isfinite(n192)
values = n192[finite].double()
delta = (n192[finite].double() - c010[finite].double()).abs()
assert all(math.isfinite(v) for v in [float(delta.mean()), float(delta.max())])
rows = []
for row in range(9):
    mask = finite[row]
    vals = n192[row, mask].double()
    diffs = (vals - c010[row, mask].double()).abs()
    rows.append({
        'row': row,
        'finite': int(mask.sum()),
        'nan': int(torch.isnan(n192[row]).sum()),
        'inf': int(torch.isinf(n192[row]).sum()),
        'finite_abs_max': float(vals.abs().max()),
        'finite_abs_median': float(vals.abs().median()),
        'finite_abs_lte_12_5': int((vals.abs() <= 12.5).sum()),
        'finite_abs_gt_1e30': int((vals.abs() > 1e30).sum()),
        'bitwise_equal_to_c010_count': int((n192[row].view(torch.uint16) == c010[row].view(torch.uint16)).sum()),
        'fp64_finite_coordinate_mean_abs_difference_from_c010': float(diffs.mean()),
        'finite_coordinate_max_abs_difference_from_c010': float(diffs.max()),
    })
report = {
    'kind': 'r066_cpu_only_stage_comparison_fp64_refinement',
    'prior_analysis': 'stage-comparison-cpu-v1.json',
    'prior_analysis_sha256': sha(run / 'stage-comparison-cpu-v1.json'),
    'source_w1_sha256': sha(run / 'w1_hidden-bf16-bits-v1.bin'),
    'c010_control_w1_sha256': sha(control / 'w1_hidden-bf16-bits-v2.bin'),
    'additional_gpu_forward_count': 0,
    'cuda_initialized_during_cpu_analysis': bool(torch.cuda.is_initialized()),
    'xg_and_reference_bitwise_equal_to_c010_control': True,
    'comparison_does_not_proclaim_c010_is_bit_exact_first_stage_oracle': True,
    'rows': rows,
    'finite_elements': int(finite.sum()),
    'nan_elements': int(torch.isnan(n192).sum()),
    'inf_elements': int(torch.isinf(n192).sum()),
    'finite_abs_max': float(values.abs().max()),
    'finite_abs_median': float(values.abs().median()),
    'finite_abs_lte_12_5': int((values.abs() <= 12.5).sum()),
    'finite_abs_gt_1e30': int((values.abs() > 1e30).sum()),
    'fp64_finite_coordinate_mean_abs_difference_from_c010': float(delta.mean()),
    'n192_nonfinite_values_present_in_all_nine_rows': all(r['nan'] + r['inf'] > 0 for r in rows),
    'n192_extreme_finite_values_present_in_all_nine_rows': all(r['finite_abs_gt_1e30'] > 0 for r in rows),
    'c010_hidden_abs_max': float(c010.double().abs().max()),
    'root_cause_proven': False,
    'candidate_created': False,
    'timing_samples': 0,
}
assert not report['cuda_initialized_during_cpu_analysis']
out = run / 'stage-comparison-cpu-v2.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print(json.dumps(report, indent=2, allow_nan=False))

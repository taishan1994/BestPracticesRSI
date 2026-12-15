"""Compare retained N192 stage bits against same-sample C010 on CPU only."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import torch

run = Path(__file__).resolve().parent
project = run.parents[1]
control = project / 'runs/r063-c010-memcheck-staging-control'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def load_bits(path, rows, columns):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint16).view(torch.bfloat16).reshape(rows, columns)

assert sha(run / 'gathered_x-bf16-bits-v1.bin') == sha(control / 'gathered_x-bf16-bits-v2.bin')
assert sha(run / 'reference-output-bf16-bits-v1.bin') == sha(control / 'reference-output-bf16-bits-v2.bin')
a = load_bits(run / 'w1_hidden-bf16-bits-v1.bin', 9, 2048)
b = load_bits(control / 'w1_hidden-bf16-bits-v2.bin', 9, 2048)
assert bool(torch.isfinite(b).all())
finite = torch.isfinite(a)
au = a.view(torch.uint16)
bu = b.view(torch.uint16)
compare = []
for row in range(9):
    valid = finite[row]
    delta = (a[row, valid].float() - b[row, valid].float()).abs()
    compare.append({
        'row': row, '.finite': int(valid.sum()),
        'nan': int(torch.isnan(a[row]).sum()), 'inf': int(torch.isinf(a[row]).sum()),
        'bitwise_equal_to_c010_count': int((au[row] == bu[row]).sum()),
        'finite_coordinate_max_abs_difference_from_c010': float(delta.max()),
        'finite_coordinate_mean_abs_difference_from_c010': float(delta.mean()),
        'poison_ffff_count': int((au[row] == 0xffff).sum()),
    })
blocks = []
for first in range(0, 2048, 128):
    a_block = au[:, first:first + 128]
    b_block = bu[:, first:first + 128]
    blocks.append({'first_col': first, 'end_col': first + 128,
                   'exact_bits_when_c010': int((a_block == b_block).sum()),
                   'total_bits': 9 * 128,
                   'nan': int(torch.isnan(a[:, first:first + 128]).sum()),
                   'inf': int(torch.isinf(a[:, first:first + 128]).sum())})
nonfinite_bits = Counter(hex(int(value)) for value in au[~finite].tolist())
w2 = load_bits(run / 'w2_down-bf16-bits-v1.bin', 9, 4096)
output = load_bits(run / 'output-bf16-bits-v1.bin', 1, 4096)
report = {
    'kind': 'r066_cpu_only_stage_comparison_to_c010_control',
    'additional_gpu_forward_count': 0,
    'cuda_initialized_during_cpu_analysis': bool(torch.cuda.is_initialized()),
    'xg_and_reference_bitwise_equal_to_c010_control': True,
    'comparison_does_not_proclaim_c010_is_bit_exact_first_stage_oracle': True,
    'rows': compare, '128_column_blocks': blocks,
    'nonfinite_bits': dict(nonfinite_bits),
    'nonfinite_first64_coordinates': (~finite).nonzero(as_tuple=False)[:64].tolist(),
    'c010_hidden_max_abs': float(b.float().abs().max()),
    'w2_poison_ffff_per_row': [(w2_uint16_row == 0xffff).sum().item() for w2_uint16_row in w2.view(torch.uint16)],
    'n192_output_nan': int(torch.isnan(output).sum()),
    'w2_down_all_nan_proven_in_saved_bits': bool(torch.isnan(w2).all()),
    'candidate_promoted': False, 'timing_samples': 0,
}
assert not report['cuda_initialized_during_cpu_analysis']
(run / 'stage-comparison-cpu-v1.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

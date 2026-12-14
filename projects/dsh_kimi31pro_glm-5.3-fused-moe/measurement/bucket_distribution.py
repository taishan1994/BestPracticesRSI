"""Measure route-count skew and compute alternative bucket-row budgets.

Pure analysis on actual get_inputs() route IDs, in the same GPU6 image/seed.
Does not alter any reference weights or grader results. It is a diagnostic
input to a small M-group candidate, not a claimed performance score.
"""
from pathlib import Path
import json
import sys
import torch


ROOT = Path('/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
sys.path.insert(0, str(ROOT))
import reference

reference.T = 512
torch.manual_seed(2026)
_, ids, _ = [t.cuda() for t in reference.get_inputs()]
counts = torch.bincount(ids.reshape(-1), minlength=256)
active = counts > 0
nonzero = counts[active].to(torch.int64)
Mglobal = int(((nonzero.max() + 15) // 16 * 16).item())
Eactive = int(active.sum().item())
baseline = Mglobal * Eactive
rows = int(nonzero.sum().item())
report = {
    'T': 512,
    'active_experts': Eactive,
    'max_count': int(nonzero.max().item()),
    'true_rows': rows,
    'global_M': Mglobal,
    'baseline_M_padded_rows': baseline,
    'count_quantiles': [int(x) for x in torch.quantile(nonzero.float(), torch.tensor([0,.1,.25,.5,.75,.9,1.0], device='cuda'))],
    'buckets': [],
}
for cap in (8, 16, 24, 32, 48, 64):
    selected = nonzero <= cap
    mrows = int(nonzero[selected].sum().item())
    args = [cap, int(selected.sum().item()), rows - mrows,
            int(((mrows.nonzero().size(0) if False else selected.sum()) * cap).item())]
    report['buckets'].append({
        'cap': cap,
        'expert_count': args[1],
        'true_rows_in_cap': args[2],
        'padded_rows_if_all_column_M_is_cap': args[3],
        'percent_of_experts': float(selected.float().mean()),
    })
# An implementable two-stage alternative retaining the existing batched pitfalls:
# subgroup all counts<=16 with M=16 and remaining with a capped/dynamic M.
for cap in (8, 16, 32):
    small = nonzero <= cap
    big = ~small
    small_padded = int(small.sum().item()) * cap if cap >= 16 else -1
    big_m = int(((nonzero[big].max() + 15)//16 * 16).item())
    macro = big_m * int(big.sum().item())
    report.setdefault('two_groups', []).append({
        'small_cap': cap,
        'small_padded_rows': small_padded,
        'other_expert_M': big_m,
        'other_padded_rows': macro,
        'big_group_count': int(big.sum().item()),
    })
print(json.dumps(report, indent=2), flush=True)
Path('/kb/work/bucket_counts_t512.json').write_text(json.dumps(report, indent=2))

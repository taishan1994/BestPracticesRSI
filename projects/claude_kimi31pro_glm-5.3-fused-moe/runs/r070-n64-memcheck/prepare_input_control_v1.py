"""Validate unmodified CPU get_inputs, including genuine duplicate route IDs; no CUDA."""
from pathlib import Path
import hashlib
import importlib.util
import json
import torch

run = Path(__file__).resolve().parent
problem = run.parents[1] / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('r070_preserved_cpu_input_control', problem / 'reference.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
controls = []
with torch.device('cpu'):
    for t in [1, 63, 64, 65, 127, 128, 129, 8192]:
        reference.T = t
        torch.manual_seed(42)
        inputs = reference.get_inputs()
        assert all(value.device.type == 'cpu' for value in inputs)
        assert [tuple(value.shape) for value in inputs] == [(t, 4096), (t, 8), (t, 8)]
        assert inputs[0].dtype == inputs[2].dtype == torch.bfloat16
        assert inputs[1].dtype == torch.int64
        assert all(torch.isfinite(value).all().item() for value in (inputs[0], inputs[2]))
        assert bool(((inputs[1] >= 0) & (inputs[1] < 256)).all().item())
        controls.append({
            'T': t, 'generation_device': 'cpu', 'seed': 42,
            'input_shapes': [list(value.shape) for value in inputs],
            'input_dtypes': [str(value.dtype) for value in inputs],
            'routed_slots': 8 * t,
            'unique_expert_id_values_across_all_slots': int(inputs[1].unique().numel()),
            'asserted_eight_distinct_experts_per_token': False,
        })
assert controls[1]['T'] == 63
assert controls[1]['unique_expert_id_values_across_all_slots'] == 213
result = {
    'kind': 'official_get_inputs_cpu_preparation_validation',
    'cuda_executed': False, 'n64_candidate_executed': False,
    'protocol': 'unmodified CPU reference.get_inputs(); N64 driver transfers unchanged tensors to CUDA',
    'reference_sha256': sha(problem / 'reference.py'),
    'no_routes_filtered_no_seeds_changed_no_input_deduplication': True,
    'rejected_assumption': '8*T all-distinct integer IDs is not guaranteed by get_inputs and is not required by checker.',
    'cases': controls,
    'prior_host_attempts': [
        'First control attempted generator-default CPU and stopped on all-input-device assertion at T=1.',
        'Second explicit-CPU control printed T=1 cpu/unique 8 then T=63 cpu/unique 213 and stopped on uniqueness assertion.',
    ],
}
run_result = run / 'input-preparation-control-v1.json'
assert not run_result.exists()
run_result.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(result, indent=2))

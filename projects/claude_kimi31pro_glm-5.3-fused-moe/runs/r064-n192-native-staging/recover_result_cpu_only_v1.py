"""Recover R064 from already saved BF16 stage bytes; no GPU forward or timing."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

run = Path(__file__).resolve().parent
project = run.parents[1]
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
build = project / 'runs/r061-n192-static-resource-audit/build-n192-sm120-v1'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / 'diagnostic-result-v2.json').exists()
launcher = json.loads((run / 'native-v1.log.launcher.json').read_text())
assert launcher['exit_code'] == 1 and launcher['command'] == [
    '/usr/bin/python3', str(run / 'native_stage_driver_v1.py')]
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
log = (run / 'native-v1.log').read_text()
assert log.count('BEFORE_REAL_FORWARD') == log.count('AFTER_REAL_FORWARD') == 1
assert 'uninstrumented CUDA completion; no timing recorded' in log
assert 'The size of tensor a (36864)' in log
assert log.index('AFTER_REAL_FORWARD') < log.index('Traceback')

prior = json.loads((project / 'runs/r062-n192-failure-memory-staging/diagnostic-result-v1.json').read_text())
for name, expected in prior['source_sha256'].items():
    assert sha(problem / name) == expected
assert sha(build / 'moe_fused_silu.cuda.o') == prior['object_sha256']
assert sha(build / 'glm52_moe_n192_prototype.so') == prior['extension_sha256']
driver_source = (run / 'native_stage_driver_v1.py').read_text()
wrapper_source = (problem / 'solution.py').read_text()
assert 'actual_out = sol(*inputs)' in driver_source and 'sol._workspaces[' not in driver_source
assert 'workspace = self._workspaces.get(key)' in wrapper_source
assert 'self._workspaces[key] = workspace' in wrapper_source

import torch
import yaml
sys.path.insert(0, str(project / 'benchmarks/src'))
from eval.correctness import check_correctness

spec = importlib.util.spec_from_file_location('r064_saved_cpu_reference', problem / 'reference.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module=reference)
reference.T = 1
torch.default_generator.manual_seed(42)
inputs = reference.get_inputs()
assert inputs[0].shape == (1, 4096) and inputs[0].dtype == torch.bfloat16
assert inputs[1].shape == (1, 8) and inputs[1].dtype == torch.int64
assert inputs[2].shape == (1, 8) and inputs[2].dtype == torch.bfloat16
assert inputs[1].unique().numel() == 8
assert not torch.cuda.is_initialized()

def bits(name):
    path = run / f'{name}-bf16-bits-v1.bin'
    raw = path.read_bytes()
    return torch.frombuffer(bytearray(raw), dtype=torch.uint16), raw

def stage(name, shape):
    raw_uint16, raw = bits(name)
    assert raw_uint16.numel() == int(torch.tensor(shape).prod())
    tensor = raw_uint16.view(torch.bfloat16).reshape(shape)
    finite = torch.isfinite(tensor)
    bad_indices = (~finite).nonzero(as_tuple=False)[:16].tolist()
    return {
        'shape': list(shape), 'elements': tensor.numel(),
        'finite': int(finite.sum()), 'nan': int(torch.isnan(tensor).sum()),
        'inf': int(torch.isinf(tensor).sum()), 'all_finite': bool(finite.all()),
        'poison_ffff_count': int((raw_uint16 == 0xffff).sum()),
        'nonfinite_diag': [
            {'index': index, 'bf16_bits': hex(int(raw_uint16.reshape(shape)[tuple(index)]))}
            for index in bad_indices
        ],
        'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'bitwise_equal_to_r062': raw == (project / 'runs/r062-n192-failure-memory-staging' /
                                        f'{name}-bf16-bits-v1.bin').read_bytes(),
    }, tensor

stages = {}
values = {}
for name, shape in [('gathered_x', (9, 4096)), ('w1_hidden', (9, 2048)),
                    ('w2_down', (9, 4096)), ('output', (1, 4096))]:
    stages[name], values[name] = stage(name, shape)
_, reference_out = stage('reference-output', (1, 4096))
meta = yaml.safe_load((problem / 'problem.yaml').read_text())
ok, message = check_correctness(reference_out.float(), values['output'].float(),
                                dtype=torch.bfloat16, override=meta.get('tolerance'))
xg = values['gathered_x'].view(torch.uint16)
true_x = inputs[0].view(torch.uint16)
row_matches = (xg == true_x).all(dim=1).tolist()
result = {
    'kind': 'r064_native_frozen_n192_saved_stage_cpu_recovery',
    'original_driver_sha256': sha(run / 'native_stage_driver_v1.py'),
    'cpu_recovery_sha256': sha(Path(__file__).resolve()),
    'diagnosis_before_sha256': sha(run / 'diagnosis-before.md'),
    'original_driver_exit_code': launcher['exit_code'],
    'post_forward_host_serialization_error': True,
    'execution_instrumentation': 'none', 'compute_sanitizer_executed': False,
    'original_forward_after_sync_marker_count': 1,
    # Saved stage bytes are evidence; recovery does not reconstruct GPU state.
    'additional_solution_forward_count': 0, 'additional_reference_forward_count': 0,
    'cuda_initialized_during_recovery': bool(torch.cuda.is_initialized()),
    'source_sha256': prior['source_sha256'],
    'object_sha256': sha(build / 'moe_fused_silu.cuda.o'),
    'extension_sha256': prior['extension_sha256'],
    'input': {'T': 1, 'seed': 42, 'shape': [1, 4096], 'expert_ids': inputs[1].tolist()},
    'saved_input_matches_r062': inputs[1].tolist() == prior['input']['expert_ids'],
    'new_weight_initialization': prior['new_weight_initialization'],
    'workspace_poison_byte': 255, 'actual_n192_forward_count': 1,
    'standalone_workspace_passed_to_n192_forward': False,
    'saved_stage_bytes_bound_to_actual_n192_workspace': False,
    'workspace_ownership_reason': 'Model.forward allocated a separate internal workspace; detached poison was inspected',
    'reference_output_all_finite': bool(torch.isfinite(reference_out).all()),
    'official_check_correctness_pass': bool(ok),
    'official_check_message': message,
    'nominal_tolerance': meta['tolerance']['bfloat16'],
    'xg_matches_nine_true_rows': all(row_matches), 'xg_row_matches': row_matches,
    'stages': stages,
    'recovery_used_only_saved_bits_for_outputs': True,
    'timing_samples': 0, 'formal_correctness_records': 0,
    'candidate_created': False, 'official_peak_fraction': None,
}
assert result['reference_output_all_finite']
assert result['input']['expert_ids'] == prior['input']['expert_ids']
result['cuda_initialized_during_recovery'] = bool(torch.cuda.is_initialized())
assert not result['cuda_initialized_during_recovery']
(run / 'diagnostic-result-v2.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))

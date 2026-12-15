"""Independent N64 direct-SO memcheck; eight one-shot cases, no timing."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import os


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = Path(__file__).resolve().parent
project = run.parents[1]
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
prior = project / 'runs/r069-n64-native-and-state-gates'
build = project / 'runs/r068-n64-local-admission/build-n64-sm120-v1'
extension_path = build / 'glm52_moe_n64_prototype.so'
object_path = build / 'moe_fused_silu.cuda.o'
result_path = run / 'memcheck-result-v1.json'
expected_sources = {
    'moe_fused_silu.cu': '2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba',
    'solution.py': '747f024c9e68734f2212a7a8f69a3a896cd7b25b85f0304b01841ed777c834ca',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
}
expected_object = '92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e'
expected_extension = '7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c'
expected_trajectory = 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
uuid = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'


def guard():
    for name, digest in expected_sources.items():
        assert sha(problem / name) == digest, name
    assert sha(object_path) == expected_object
    assert sha(extension_path) == expected_extension
    assert sha(prior / 'evidence-manifest-v1.json') == 'eeaa5222e32be3c0858c39adb6c9b623e7a98d7c4f73b7413d02448feba2a634'
    assert sha(project / 'observability/trajectory.json') == expected_trajectory


guard()
assert not result_path.exists(), 'one-shot result must not be overwritten'
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'
os.environ['GLM_MOE_VERBOSE'] = '0'

import torch

assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert str(properties.uuid) == uuid.removeprefix('GPU-')
assert (properties.major, properties.minor) == (12, 0)
assert properties.multi_processor_count == 188
torch.set_float32_matmul_precision('highest')

reference = load_module('r070_unchanged_n64_reference', problem / 'reference.py')
solution = load_module('glm52_moe_n64_prototype', extension_path)
assert Path(solution.__file__).resolve() == extension_path.resolve()
guard()

# The reference module supplies genuine full parameters only; its forward is not run.
with torch.device('cuda:0'):
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    initial_rng_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    parameters = reference.Model(1, 256, 8, 1, 4096, 2048).eval()
    with torch.no_grad():
        packed = tuple(solution.pack_weights(
            parameters.w1_routed, parameters.w2_routed,
            parameters.w1_shared, parameters.w2_shared))
torch.cuda.synchronize()
parameter_shapes = {name: list(value.shape) for name, value in {
    'w1_routed': parameters.w1_routed, 'w2_routed': parameters.w2_routed,
    'w1_shared': parameters.w1_shared, 'w2_shared': parameters.w2_shared}.items()}
assert parameter_shapes == {'w1_routed': [256, 4096, 4096],
                            'w2_routed': [256, 4096, 2048],
                            'w1_shared': [1, 4096, 4096],
                            'w2_shared': [1, 4096, 2048]}
assert all(value.dtype == torch.bfloat16 and value.is_cuda and value.is_contiguous()
           for value in (parameters.w1_routed, parameters.w2_routed,
                         parameters.w1_shared, parameters.w2_shared))

planned_t = [1, 63, 64, 65, 127, 128, 129, 8192]
records = []
workspaces = []  # Retain each caller-owned allocation until the entire diagnostic finishes.
started_at = datetime.now(timezone.utc)

for index, token_count in enumerate(planned_t):
    reference.T = token_count
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    with torch.device('cuda:0'):
        inputs = reference.get_inputs()
    assert tuple(inputs[0].shape) == (token_count, 4096)
    assert tuple(inputs[1].shape) == (token_count, 8)
    assert tuple(inputs[2].shape) == (token_count, 8)
    assert inputs[0].dtype == inputs[2].dtype == torch.bfloat16
    assert inputs[1].dtype == torch.int64
    assert inputs[1].unique().numel() == 8 * token_count
    assert bool(((inputs[1] >= 0) & (inputs[1] < 256)).all().item())
    assert bool(torch.isfinite(inputs[0]).all().item())
    assert bool(torch.isfinite(inputs[2]).all().item())
    workspace_bytes = int(solution.workspace_bytes(token_count))
    assert workspace_bytes > 0
    workspace = torch.full((workspace_bytes,), 255, dtype=torch.uint8, device='cuda:0')
    assert bool((workspace == 255).all().item())
    workspaces.append(workspace)
    print(f'START_MEMCHECK_CASE {index}: T={token_count}, real_work_rows={token_count * 9}', flush=True)
    with torch.no_grad():
        output = solution.forward(*inputs, *packed, workspace)
    torch.cuda.synchronize()
    assert tuple(output.shape) == (token_count, 4096)
    assert output.dtype == torch.bfloat16 and output.is_cuda
    finite = torch.isfinite(output)
    assert bool(finite.all().item()), f'N64 nonfinite output at T={token_count}'
    records.append({
        'case_index': index, 'T': token_count, 'input_seed': 42,
        'real_token_count': token_count, 'real_routed_assignments': token_count * 8,
        'real_shared_expert_count': 1, 'real_work_rows_including_shared': token_count * 9,
        'input_shapes': [list(value.shape) for value in inputs],
        'input_dtypes': [str(value.dtype) for value in inputs],
        'input_expert_ids_unique': int(inputs[1].unique().numel()),
        'workspace_bytes': workspace_bytes, 'workspace_poison_byte': 255,
        'workspace_poison_verified_before_forward': True,
        'output_shape': list(output.shape), 'output_dtype': str(output.dtype),
        'output_elements': output.numel(), 'finite_elements': int(finite.sum().item()),
        'output_all_finite': True,
        'cuda_synchronized_after_forward': True,
    })
    guard()
    print(f'END_MEMCHECK_CASE {index}: T={token_count}, finite BF16 output', flush=True)

assert len(records) == len(planned_t) == 8
assert sum(case['real_work_rows_including_shared'] for case in records) == 78921 == 9 * sum(planned_t)
result = {
    'kind': 'r070_independent_n64_direct_so_memcheck_no_timing',
    'status': 'eight_forwards_completed_pending_raw_sanitizer_exit_verification',
    'started_at_utc': started_at.isoformat(),
    'finished_at_utc': datetime.now(timezone.utc).isoformat(),
    'device_uuid': uuid, 'device': torch.cuda.get_device_name(0),
    'compute_capability': [properties.major, properties.minor],
    'multi_processor_count': properties.multi_processor_count,
    'source_sha256': expected_sources,
    'object_sha256': sha(object_path), 'extension_sha256': sha(extension_path),
    'reference_so_loaded_directly': str(Path(solution.__file__).resolve()),
    'reference_forward_count': 0,
    'actual_n64_forward_count': len(records),
    'actual_n192_forward_count': 0,
    'planned_t': planned_t, 'completed_cases': records,
    'weight_initialization': {
        'seed_all_cuda_generators': 2026, 'initial_cuda_rng_state_sha256': initial_rng_sha,
        'shapes': parameter_shapes, 'dtype': 'torch.bfloat16',
        'container': 'unchanged reference.Model parameters; never a reduced or copied output',
    },
    'entrypoint': 'Direct import of hash-pinned N64 SO; explicit real pack_weights, poisoned workspace, forward.',
    'python_cache_wrapper_tested': False, 'prior_r069_python_wrapper_gate_passed': True,
    'workspace_allocations_retained_through_all_cases': len(workspaces),
    'raw_sanitizer_log': str(run / 'memcheck-v1.log'),
    'sanitizer_exit_verified': None, 'raw_zero_error_summary_verified': None,
    'formal_correctness_records_this_round': 0,
    'formal_timing_samples': 0, 'timing_admitted': False,
    'profiler_invoked': False, 'official_benchmark_invoked': False,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'knowledge_uses': [],
}
result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
print('EIGHT_N64_FORWARDS_COMPLETE; raw sanitizer summary remains to be checked', flush=True)
print(json.dumps({'actual_n64_forward_count': len(records),
                  'T': planned_t, 'status': result['status'],
                  'result_sha256': sha(result_path)}, indent=2), flush=True)

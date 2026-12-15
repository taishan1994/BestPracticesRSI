"""One uninstrumented frozen N192 diagnostic, matching R062 conditions, no timing."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

run = Path(__file__).resolve().parent
project = run.parents[1]
previous = project
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
build = project / 'runs/r061-n192-static-resource-audit/build-n192-sm120-v1'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'moe_fused_silu.cu': 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726',
    'solution.py': 'e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
}
for name, digest in expected.items():
    assert sha(problem / name) == digest, name
assert sha(build / 'moe_fused_silu.cuda.o') == '7dd4cb8451e4c787d600b11d8003dc69be2ecc6fb124822412a78a60c6a4b165'
assert sha(build / 'glm52_moe_n192_prototype.so') == '0bd5859f93df55d02f478a45cb501dfc35a996e56102a14ea3b8a22d7092cc1b'
assert json.loads((previous / 'runs/r061-n192-static-resource-audit/unit-result-v1.json').read_text())['status'] == 'failed'
assert not (run / 'diagnostic-result-v1.json').exists()

import torch
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'
os.environ['GLM_MOE_VERBOSE'] = '0'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert str(properties.uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert (properties.major, properties.minor) == (12, 0)
assert properties.multi_processor_count == 188
torch.set_float32_matmul_precision('highest')
sys.path.insert(0, str(project / 'benchmarks/src'))
from eval.correctness import check_correctness
import yaml

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

reference = load('r065_unmodified_reference', problem / 'reference.py')
solution = load('r065_retained_failed_n192', problem / 'solution.py')
assert Path(solution._ext.__file__).resolve() == (build / 'glm52_moe_n192_prototype.so').resolve()
assert sha(build / 'glm52_moe_n192_prototype.so') == '0bd5859f93df55d02f478a45cb501dfc35a996e56102a14ea3b8a22d7092cc1b'
meta = yaml.safe_load((problem / 'problem.yaml').read_text())
init = [1, 256, 8, 1, 4096, 2048]
reference.T = 1
with torch.device('cuda:0'):
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    rng_state = torch.cuda.get_rng_state(0).cpu().numpy().tobytes()
    ref = reference.Model(*init).eval()
    sol = solution.Model(*init).eval()
    sol.load_state_dict(ref.state_dict(), strict=True)
    workspace = torch.full((solution._ext.workspace_bytes(1),), 255, dtype=torch.uint8,
                           device='cuda:0')
    packed = sol._get_packed_weights()
print('BEFORE_REAL_FORWARD: one new-weight diagnostic, not R061 exact CPU-RNG reproduction', flush=True)

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
inputs = [value.cuda() for value in reference.get_inputs()]
assert inputs[0].shape == (1, 4096) and inputs[0].dtype == torch.bfloat16
assert inputs[1].shape == (1, 8) and inputs[1].dtype == torch.int64
assert inputs[2].shape == (1, 8) and inputs[2].dtype == torch.bfloat16
assert inputs[1].unique().numel() == 8
with torch.no_grad():
    expected_out = ref(*inputs)
    actual_out = solution._ext.forward(*inputs, *packed, workspace)
torch.cuda.synchronize()
print('AFTER_REAL_FORWARD: uninstrumented CUDA completion; no timing recorded', flush=True)

# This exact caller-owned workspace is the last argument to frozen N192 forward.
# Metadata locations follow the frozen make_layout's 256-byte affiliated allocation.
cursor = xg_bytes + hidden_bytes + down_bytes
metadata_offsets = {}
def metadata_ints(name, count):
    global cursor
    cursor = (cursor + 255) & ~255
    metadata_offsets[name] = cursor
    value = workspace[cursor:cursor + count * 4].view(torch.int32).cpu().tolist()
    cursor += count * 4
    return value
route_metadata = {
    'layout': dict(metadata_offsets),
    'inverse': metadata_ints('inverse', 8),
    'counts': metadata_ints('counts', 256),
    'offsets': metadata_ints('offsets', 257),
    'row_ptr_after_gather': metadata_ints('row_ptr', 256),
}
route_metadata['layout'] = dict(metadata_offsets)
route_metadata['selected_experts'] = [
    {'id': int(expert), 'count': route_metadata['counts'][int(expert)],
     'offset': route_metadata['offsets'][int(expert)]}
    for expert in inputs[1][0].cpu().tolist()
]
(run / 'route-metadata-v1.json').write_text(json.dumps(route_metadata, indent=2) + '\n')


rows = 1 * 8 + 1
xg_bytes = rows * 4096 * 2
hidden_bytes = rows * 2048 * 2
down_bytes = rows * 4096 * 2
xg = workspace[:xg_bytes].view(torch.bfloat16).clone()
hidden = workspace[xg_bytes:xg_bytes + hidden_bytes].view(torch.bfloat16).clone()
down = workspace[xg_bytes + hidden_bytes:xg_bytes + hidden_bytes + down_bytes].view(torch.bfloat16).clone()

nonfinite_samples = []
def stage(name, tensor, shape, write_bits):
    tensor = tensor.reshape(shape)
    nan = torch.isnan(tensor)
    inf = torch.isinf(tensor)
    finite = torch.isfinite(tensor)
    bad_indices = (~finite).nonzero(as_tuple=False)[:16].cpu().tolist()
    for index in bad_indices:
        nonfinite_samples.append({'stage': name, 'index': index,
                                  'bf16_bits': hex(int(tensor[tuple(index)].view(torch.uint16).item()))})
    if write_bits:
        path = run / f'{name}-bf16-bits-v1.bin'
        assert not path.exists()
        tensor.contiguous().view(torch.uint16).detach().cpu().numpy().tofile(path)
    return {'shape': list(shape), 'elements': tensor.numel(),
            'finite': int(finite.sum().item()), 'nan': int(nan.sum().item()),
            'inf': int(inf.sum().item()), 'all_finite': bool(finite.all().item()),
            'poison_ffff_count': int((tensor.view(torch.uint16) == 0xffff).sum().item()),
            'nonfinite_indices_first16': bad_indices}

stages = {'gathered_x': stage('gathered_x', xg, (9, 4096), True),
          'w1_hidden': stage('w1_hidden', hidden, (9, 2048), True),
          'w2_down': stage('w2_down', down, (9, 4096), True),
          'output': stage('output', actual_out, (1, 4096), True)}
ref_path = run / 'reference-output-bf16-bits-v1.bin'
reference_output_bits = expected_out.detach().cpu().contiguous().view(torch.uint16).numpy()
reference_output_bits.tofile(ref_path)
ok, message = check_correctness(expected_out.float(), actual_out.float(),
                                dtype=torch.bfloat16, override=meta.get('tolerance'))
result = {
    'kind': 'r065_direct_bound_n192_workspace_diagnostic',
    'forward_binding': 'solution._ext.forward(*inputs, *packed, workspace)',
    'python_model_forward_called': False,
    'packed_weights': [list(weight.shape) for weight in packed],
    'route_metadata_sha256': sha(run / 'route-metadata-v1.json'),
    'execution_instrumentation': 'none',
    'compute_sanitizer_executed': False,
    'driver_sha256': sha(Path(__file__).resolve()),
    'diagnosis_before_sha256': sha(run / 'diagnosis-before.md'),
    'uuid': os.environ['CUDA_VISIBLE_DEVICES'], 'device': torch.cuda.get_device_name(0),
    'source_sha256': expected,
    'object_sha256': sha(build / 'moe_fused_silu.cuda.o'),
    'extension_sha256': sha(build / 'glm52_moe_n192_prototype.so'),
    'input': {'T': 1, 'seed': 42, 'shape': [1, 4096], 'expert_ids': inputs[1].cpu().tolist()},
    'new_weight_initialization': {'device': 'cuda:0', 'seed_for_all_cuda_generators': 2026,
                                   'initial_cuda_rng_state_sha256': hashlib.sha256(rng_state).hexdigest(),
                                   'same_as_r061_cpu_rng_weights_claimed': False},
    'xg_matches_nine_true_rows': bool(torch.equal(
        inputs[0].view(torch.uint16).expand(9, -1).contiguous(),
        xg.contiguous().view(torch.uint16))),
    'xg_row_matches': (xg.reshape(9, 4096).view(torch.uint16) == inputs[0].view(torch.uint16)).all(dim=1).cpu().tolist(),
    'workspace_poison_byte': 255, 'actual_n192_forward_count': 1,
    'workspace_directly_passed_to_extension': True,
    'workspace_bytes': int(workspace.numel()),
    'diagnostic_route_metadata': route_metadata,
    'reference_output_all_finite': bool(torch.isfinite(expected_out).all().item()),
    'official_check_correctness_pass': bool(ok),
    'official_check_message': message,
    'nominal_tolerance': meta['tolerance']['bfloat16'],
    'same_failed_driver_repeated_for_timing': False,
    'stages': stages,
    'nonfinite_samples': nonfinite_samples,
    'timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'diagnostic_completed': True,
}
assert set(result['stages']) == {'gathered_x', 'w1_hidden', 'w2_down', 'output'}
(run / 'diagnostic-result-v1.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)

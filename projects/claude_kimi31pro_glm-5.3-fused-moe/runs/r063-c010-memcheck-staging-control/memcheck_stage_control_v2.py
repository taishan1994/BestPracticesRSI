"""One C010 instrumented staging control; no N192 forward and no timing."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

run = Path(__file__).resolve().parent
project = run.parents[1]
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
build = project / 'runs/r027-c010-device-groups-lda/build-local'
previous = project / 'runs/r062-n192-failure-memory-staging'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'moe_fused_silu.cu': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'solution.py': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
}
for name, digest in expected.items():
    assert sha(problem / name) == digest, name
assert sha(build / 'moe_fused_silu.cuda.o') == '3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f'
assert sha(build / 'glm52_moe_c010_device_groups_lda.so') == '4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6'
assert json.loads((previous / 'interpretation-v1.json').read_text())['clean_memcheck_claimed'] is False
assert not (run / 'diagnostic-result-v2.json').exists()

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

reference = load('r063_unmodified_reference', problem / 'reference.py')
solution = load('glm52_moe_c010_device_groups_lda', build / 'glm52_moe_c010_device_groups_lda.so')
assert Path(solution.__file__).resolve() == (build / 'glm52_moe_c010_device_groups_lda.so').resolve()
assert sha(build / 'glm52_moe_c010_device_groups_lda.so') == '4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6'
meta = yaml.safe_load((problem / 'problem.yaml').read_text())
init = [1, 256, 8, 1, 4096, 2048]
reference.T = 1
with torch.device('cuda:0'):
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    rng_state = torch.cuda.get_rng_state(0).cpu().numpy().tobytes()
    ref = reference.Model(*init).eval()
    sol = reference.Model(*init).eval()  # Parameter container only, not its matmul forward.
    sol.load_state_dict(ref.state_dict(), strict=True)
    workspace = torch.full((solution.workspace_bytes(1),), 255, dtype=torch.uint8,
                           device='cuda:0')
    with torch.no_grad():
        packed = tuple(solution.pack_weights(sol.w1_routed, sol.w2_routed,
                                             sol.w1_shared, sol.w2_shared))
print('BEFORE_REAL_FORWARD: C010 control under R062 weights/staging; no N192 rerun', flush=True)

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
inputs = [value.cuda() for value in reference.get_inputs()]
assert inputs[0].shape == (1, 4096) and inputs[0].dtype == torch.bfloat16
assert inputs[1].shape == (1, 8) and inputs[1].dtype == torch.int64
assert inputs[2].shape == (1, 8) and inputs[2].dtype == torch.bfloat16
assert inputs[1].unique().numel() == 8
with torch.no_grad():
    expected_out = ref(*inputs)
    actual_out = solution.forward(*inputs, *packed, workspace)
torch.cuda.synchronize()
print('AFTER_REAL_FORWARD: C010 CUDA completion; no timing recorded', flush=True)

rows = 9
xg_bytes = rows * 4096 * 2
hidden_bytes = rows * 2048 * 2
down_bytes = rows * 4096 * 2
xg = workspace[:xg_bytes].view(torch.bfloat16).clone()
hidden = workspace[xg_bytes:xg_bytes + hidden_bytes].view(torch.bfloat16).clone()
down = workspace[xg_bytes + hidden_bytes:xg_bytes + hidden_bytes + down_bytes].view(torch.bfloat16).clone()

def stage(name, tensor, shape):
    tensor = tensor.reshape(shape)
    nan = torch.isnan(tensor)
    inf = torch.isinf(tensor)
    finite = torch.isfinite(tensor)
    bad_indices = (~finite).nonzero(as_tuple=False)[:16].cpu().tolist()
    path = run / f'{name}-bf16-bits-v2.bin'
    assert not path.exists()
    tensor.contiguous().view(torch.uint16).detach().cpu().numpy().tofile(path)
    return {'shape': list(shape), 'elements': tensor.numel(),
            'finite': int(finite.sum().item()), 'nan': int(nan.sum().item()),
            'inf': int(inf.sum().item()), 'all_finite': bool(finite.all().item()),
            'nonfinite_indices_first16': bad_indices,
            'bf16_bits_first_nonfinite16': [hex(int(tensor[tuple(index)].view(torch.uint16).item()))
                                             for index in bad_indices]}

stages = {
    'gathered_x': stage('gathered_x', xg, (9, 4096)),
    'w1_hidden': stage('w1_hidden', hidden, (9, 2048)),
    'w2_down': stage('w2_down', down, (9, 4096)),
    'output': stage('output', actual_out, (1, 4096)),
}
xg_matches_nine_true_rows = bool(torch.equal(xg.reshape(9, 4096), inputs[0].expand(9, 4096)))
reference_path = run / 'reference-output-bf16-bits-v2.bin'
assert not reference_path.exists()
expected_out.detach().cpu().contiguous().view(torch.uint16).numpy().tofile(reference_path)
ok, message = check_correctness(expected_out.float(), actual_out.float(),
                                dtype=torch.bfloat16, override=meta.get('tolerance'))
result = {
    'kind': 'r063_c010_same_memcheck_staging_control_no_n192',
    'driver_sha256': sha(Path(__file__).resolve()),
    'diagnosis_before_sha256': sha(run / 'diagnosis-before.md'),
    'uuid': os.environ['CUDA_VISIBLE_DEVICES'], 'device': torch.cuda.get_device_name(0),
    'source_sha256': expected,
    'object_sha256': sha(build / 'moe_fused_silu.cuda.o'),
    'extension_sha256': sha(build / 'glm52_moe_c010_device_groups_lda.so'),
    'input': {'T': 1, 'seed': 42, 'shape': [1, 4096], 'expert_ids': inputs[1].cpu().tolist()},
    'weight_initialization': {'device': 'cuda:0', 'seed_for_all_cuda_generators': 2026,
                              'initial_cuda_rng_state_sha256': hashlib.sha256(rng_state).hexdigest(),
                              'same_driver_initialization_as_r062': True},
    'workspace_poison_byte': 255, 'actual_c010_forward_count': 1,
    'actual_n192_forward_count': 0,
    'entrypoint': 'Direct import of the hash-pinned C010 SO; explicit real pack_weights and forward; no JIT load lock wait.',
    'python_cache_wrapper_tested': False,
    'v1_pre_forward_task_stopped': True,
    'xg_matches_nine_true_rows': xg_matches_nine_true_rows,
    'xg_all_poison_ffff': bool(torch.equal(xg.view(torch.uint16),
                                           torch.full_like(xg.view(torch.uint16), 65535))),
    'reference_output_all_finite': bool(torch.isfinite(expected_out).all().item()),
    'official_check_correctness_pass': bool(ok), 'official_check_message': message,
    'nominal_tolerance': meta['tolerance']['bfloat16'],
    'stages': stages, 'timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'diagnostic_completed': True,
}
assert set(result['stages']) == {'gathered_x', 'w1_hidden', 'w2_down', 'output'}
assert result['weight_initialization']['initial_cuda_rng_state_sha256'] == 'a8f02cd10262012d33a1c2be90b4ab03bbf252d62bb11f5371301bcfccc7b1a7'
(run / 'diagnostic-result-v2.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)

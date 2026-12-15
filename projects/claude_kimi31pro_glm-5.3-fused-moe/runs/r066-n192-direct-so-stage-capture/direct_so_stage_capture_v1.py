"""One frozen direct N192 forward; save actual workspace before host analysis."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

run = Path(__file__).resolve().parent
project = run.parents[1]
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
build = project / 'runs/r061-n192-static-resource-audit/build-n192-sm120-v1'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / 'diagnostic-result-v1.json').exists()
prior = json.loads((project / 'runs/r062-n192-failure-memory-staging/diagnostic-result-v1.json').read_text())
for name, digest in prior['source_sha256'].items():
    assert sha(problem / name) == digest, name
assert sha(build / 'moe_fused_silu.cuda.o') == prior['object_sha256']
assert sha(build / 'glm52_moe_n192_prototype.so') == prior['extension_sha256']

import torch
import yaml
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert str(properties.uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert (properties.major, properties.minor) == (12, 0)
assert properties.multi_processor_count == 188
torch.set_float32_matmul_precision('highest')
sys.path.insert(0, str(project / 'benchmarks/src'))
from eval.correctness import check_correctness

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

reference = load('r066_frozen_reference', problem / 'reference.py')
extension = load('glm52_moe_n192_prototype', build / 'glm52_moe_n192_prototype.so')
reference.T = 1
init = [1, 256, 8, 1, 4096, 2048]
with torch.device('cuda:0'):
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    rng_state = torch.cuda.get_rng_state(0).cpu().numpy().tobytes()
    model = reference.Model(*init).eval()
    workspace = torch.full((extension.workspace_bytes(1),), 255, dtype=torch.uint8,
                           device='cuda:0')
    with torch.no_grad():
        packed = tuple(extension.pack_weights(
            model.w1_routed, model.w2_routed, model.w1_shared, model.w2_shared))
print('BEFORE_REAL_FORWARD: direct retained SO, bound workspace, one forward only', flush=True)

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
inputs = [value.cuda() for value in reference.get_inputs()]
assert inputs[0].shape == (1, 4096) and inputs[0].dtype == torch.bfloat16
assert inputs[1].shape == (1, 8) and inputs[1].dtype == torch.int64
assert inputs[2].shape == (1, 8) and inputs[2].dtype == torch.bfloat16
assert inputs[1].unique().numel() == 8
with torch.no_grad():
    expected_out = model(*inputs)
    actual_out = extension.forward(*inputs, *packed, workspace)
torch.cuda.synchronize()
print('AFTER_REAL_FORWARD: one direct frozen-object forward completed and synced', flush=True)

# All actual N192 output and caller-owned workspace bytes are frozen on CPU first.
workspace_cpu = workspace.cpu()
output_cpu = actual_out.cpu()
reference_cpu = expected_out.cpu()
xg_bytes = 9 * 4096 * 2
hidden_bytes = 9 * 2048 * 2
down_bytes = 9 * 4096 * 2
saved = {
    'gathered_x': workspace_cpu[:xg_bytes].view(torch.bfloat16).reshape(9, 4096),
    'w1_hidden': workspace_cpu[xg_bytes:xg_bytes + hidden_bytes].view(torch.bfloat16).reshape(9, 2048),
    'w2_down': workspace_cpu[xg_bytes + hidden_bytes:xg_bytes + hidden_bytes + down_bytes].view(torch.bfloat16).reshape(9, 4096),
    'output': output_cpu.reshape(1, 4096),
    'reference_output': reference_cpu.reshape(1, 4096),
}
stages = {}
for name, tensor in saved.items():
    assert tensor.is_contiguous()
    assert tensor.shape in {(9, 4096), (9, 2048), (1, 4096)}
    tensor = tensor.reshape(-1)  # Flatten only the CPU copy, not the diagnostic input.
    filename = 'reference-output-bf16-bits-v1.bin' if name == 'reference_output' else f'{name}-bf16-bits-v1.bin'
    path = run / filename
    assert not path.exists()
    tensor.view(torch.uint16).numpy().tofile(path)
    finite = torch.isfinite(tensor)
    stages[name] = {
        'shape': [1, 4096] if name in {'output', 'reference_output'} else list(saved[name].shape),
        'elements': tensor.numel(), 'finite': int(finite.sum()),
        'nan': int(torch.isnan(tensor).sum()), 'inf': int(torch.isinf(tensor).sum()),
        'all_finite': bool(finite.all()),
        'poison_ffff_count': int((tensor.view(torch.uint16) == 0xffff).sum()),
        'nonfinite_indices_first16': (~finite).nonzero(as_tuple=False)[:16].tolist(),
        'raw_sha256': sha(path),
    }

# Optional post-save observations cannot cause loss of the actual GPU bytes.
cursor = xg_bytes + hidden_bytes + down_bytes
layout = {}
metadata = {}
for name, count in [('inverse', 8), ('counts', 256), ('offsets', 257), ('row_ptr', 256)]:
    cursor = (cursor + 255) & ~255
    layout[name] = cursor
    metadata[name] = workspace_cpu[cursor:cursor + count * 4].view(torch.int32).tolist()
    cursor += count * 4
route_metadata = {'layout': layout, **metadata}
(run / 'route-metadata-v1.json').write_text(json.dumps(route_metadata, indent=2) + '\n')
ids = inputs[1][0].cpu().tolist()
rows_match = (saved['gathered_x'].view(torch.uint16) == inputs[0].cpu().view(torch.uint16)).all(dim=1).tolist()
ok, message = check_correctness(saved['reference_output'], saved['output'],
                                dtype=torch.bfloat16,
                                override=yaml.safe_load((problem / 'problem.yaml').read_text()).get('tolerance'))
result = {
    'kind': 'r066_direct_frozen_n192_actual_workspace_saved',
    'driver_sha256': sha(Path(__file__).resolve()),
    'diagnosis_before_sha256': sha(run / 'diagnosis-before.md'),
    'source_sha256': prior['source_sha256'],
    'object_sha256': sha(build / 'moe_fused_silu.cuda.o'),
    'extension_sha256': sha(build / 'glm52_moe_n192_prototype.so'),
    'extension_load_path': str(build / 'glm52_moe_n192_prototype.so'),
    'UUID_visible': os.environ['CUDA_VISIBLE_DEVICES'],
    'input': {'T': 1, 'seed': 42, 'expert_ids': [ids], 'shape': [1, 4096]},
    'new_weight_initialization': {
        'device': 'cuda:0', 'seed_for_all_cuda_generators': 2026,
        'initial_cuda_rng_state_sha256': hashlib.sha256(rng_state).hexdigest(),
        'exact_r061_cpu_weight_sample_claimed': False,
    },
    'workspace_poison_byte': 255, 'workspace_bytes': int(workspace.numel()),
    'workspace_directly_passed_to_extension': True,
    'workspace_cpu_copy_taken_after_forward_and_sync': True,
    'raw_stage_and_output_files_written_before_optional_analysis': True,
    'python_model_forward_called': False, 'actual_n192_forward_count': 1,
    'packed_weight_shapes': [list(weight.shape) for weight in packed],
    'xg_row_matches': rows_match, 'xg_matches_nine_true_rows': all(rows_match),
    'route_metadata': route_metadata,
    'selected_expert_counts': {str(expert): metadata['counts'][expert] for expert in ids},
    'stages': stages,
    'reference_output_all_finite': stages['reference_output']['all_finite'],
    'official_check_correctness_pass': bool(ok), 'official_check_message': message,
    'unchanged_checker': 'eval.correctness.check_correctness',
    'timing_samples': 0, 'formal_correctness_records': 0,
    'candidate_created': False, 'official_peak_fraction': None,
}
assert set(stages) == {'gathered_x', 'w1_hidden', 'w2_down', 'output', 'reference_output'}
assert len(rows_match) == 9
assert all(metadata['counts'][expert] == 1 for expert in ids)
assert len(route_metadata['inverse']) == 8 and route_metadata['offsets'][-1] == 8
outfile = run / 'diagnostic-result-v1.json'
assert not outfile.exists()
outfile.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)

"""H34 conditional six-shape C010/N192 paired diagnostic, never an official score."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import time

run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[2]
problems = {
    'c010': project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda',
    'n192': project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype',
}
builds = {'c010': project / 'runs/r060-production-grouped-dram-profile/build-c010-sm120-v1',
          'n192': run / 'build-n192-sm120-v1'}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'c010': {'cuda': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
             'solution': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
             'object': '5ee8876ecde28a2cf4c18fd990f4b9c0c8e1efe03d06c32eeabb1b6ed778fc2f',
             'extension': 'cb60683dbd4709b7c2d7e6b7a10369f079e1d32908a44874ce7c87965055fdb3'},
    'n192': {'cuda': 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726',
             'solution': 'e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b',
             'object': '7dd4cb8451e4c787d600b11d8003dc69be2ecc6fb124822412a78a60c6a4b165',
             'extension': '0bd5859f93df55d02f478a45cb501dfc35a996e56102a14ea3b8a22d7092cc1b'},
}
libnames = {'c010': 'glm52_moe_c010_device_groups_lda.so', 'n192': 'glm52_moe_n192_prototype.so'}
assert sha(run / 'timing-gate-preregistration-v1.md')
for name, problem in problems.items():
    assert sha(problem / 'moe_fused_silu.cu') == expected[name]['cuda']
    assert sha(problem / 'solution.py') == expected[name]['solution']
    assert sha(builds[name] / 'moe_fused_silu.cuda.o') == expected[name]['object']
    assert sha(builds[name] / libnames[name]) == expected[name]['extension']
unit = json.loads((run / 'unit-result-v1.json').read_text())
assert unit['status'] == 'passed' and not unit['candidate_created']
assert unit['forward_count'] == unit['reference_matched_pass_count'] >= 130
assert unit['driver_sha256'] == sha(run / 'unit_n192_v1.py')
assert unit['static_source_object_sha256'] == expected['n192']['object']
assert unit['extension_sha256'] == expected['n192']['extension']
assert len([r for r in unit['records'] if r['kind'] == 'reference_matched_numeric_case']) == 121
assert not (run / 'paired-timing-result-v1.json').exists()

import torch
os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert str(properties.uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert (properties.major, properties.minor) == (12, 0)
assert properties.multi_processor_count == 188
import yaml

def load(name, path, build):
    os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
    os.environ['GLM_MOE_VERBOSE'] = '0'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module._ext.__file__).resolve() == (build / libnames[name.split('_')[-1]]).resolve()
    return module

reference = load('r061_timing_reference', problems['c010'] / 'reference.py', builds['c010'])
assert not hasattr(reference, '_ext')
reference.T = 4096
# Numeric and output-preservation testing is complete in the separate unit process.
from importlib import import_module
import sys
sys.path.insert(0, str(project / 'benchmarks'))
from src.eval.timing import _L2_FLUSH_BYTES
modules = {}
for label in ('c010', 'n192'):
    os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
    spec = importlib.util.spec_from_file_location(f'r061_timing_{label}', problems[label] / 'solution.py')
    module = importlib.util.module_from_spec(spec)
    os.environ['KERNELBENCH_BUILD_DIR'] = str(builds[label])
    spec.loader.exec_module(module)
    assert Path(module._ext.__file__).resolve() == (builds[label] / libnames[label]).resolve()
    modules[label] = module

def clocks():
    try:
        output = subprocess.run(
            ['nvidia-smi', '-i', '6', '--query-gpu=clocks.sm,clocks.mem',
             '--format=csv,noheader,nounits'], capture_output=True, encoding='utf-8',
            timeout=10, check=True).stdout.strip()
        return [int(x.strip()) for x in output.split(',')]
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return None

def timed(function, flush):
    for _ in range(10):
        with torch.no_grad():
            function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(15):
        flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            output = function()
        stop.record()
        stop.synchronize()
        assert output.shape[1:] == (4096,) and output.dtype == torch.bfloat16
        samples.append(start.elapsed_time(stop))
    return samples

result = {
    'kind': 'r061_h34_six_shape_whole_forward_paired_diagnostic',
    'preregistration_sha256': sha(run / 'timing-gate-preregistration-v1.md'),
    'driver_sha256': sha(Path(__file__).resolve()), 'uuid': os.environ['CUDA_VISIBLE_DEVICES'],
    'device_name': torch.cuda.get_device_name(0), 'source_objects': expected,
    'unit_driver_sha256': unit['driver_sha256'], 'unit_passed_forward_count': unit['forward_count'],
    'official_shape_T_order': [4096, 4127, 1, 8192, 512, 1000],
    'warmup_per_implementation_per_round': 10, 'samples_per_implementation_per_round': 15,
    'l2_flush_bytes': _L2_FLUSH_BYTES, 'input_seed': 2026, 'paired_rounds_per_shape': 5,
    'official_peak_fraction': None, 'candidate_created': False,
    'status': 'running', 'shapes': [], 'knowledge_uses': [],
}
for T in [4096, 4127, 1, 8192, 512, 1000]:
    reference.T = T
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    inputs = [value.cuda() for value in reference.get_inputs()]
    models, functions = {}, {}
    # Construct on GPU like prior full-shape diagnostics; then use identical parameters.
    for label in ('c010', 'n192'):
        with torch.device('cuda:0'):
            torch.manual_seed(2026)
            models[label] = modules[label].Model(T, 256, 8, 1, 4096, 2048).eval()
        functions[label] = lambda label=label: models[label](*inputs)
        if label == 'n192':
            models[label].load_state_dict(models['c010'].state_dict(), strict=True)
        for parameter in models[label].parameters():
            assert parameter.dtype == torch.bfloat16 and parameter.is_cuda
        with torch.no_grad():
            packed = models[label]._get_packed_weights()
            first = functions[label]()
        assert first.shape == (T, 4096) and first.dtype == torch.bfloat16
        assert torch.isfinite(first).all().item(), f'Nonfinite {label} T={T}'
        assert len(packed) == 4
    shape = {'T': T, 'output_shape_dtype_finitude_checked': True, 'rounds': []}
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device='cuda:0')
    # Untimed stabilization only; separate from mandated in-round warmups.
    for _ in range(20):
        with torch.no_grad():
            functions['c010']()
            functions['n192']()
    torch.cuda.synchronize()
    for round_index in range(5):
        before, after, error = clocks(), None, None
        measurements = {}
        for label in ('c010', 'n192') if round_index % 2 == 0 else ('n192', 'c010'):
            samples = timed(functions[label], flush)
            measurements[label] = {'samples_ms': samples, 'median_ms': statistics.median(samples),
                                   'min_ms': min(samples), 'max_ms': max(samples)}
        after = clocks()
        shape['rounds'].append({'round': round_index, 'before_clocks_sm_mem_mhz': before,
                                'after_clocks_sm_mem_mhz': after, 'valid': before is not None and before == after,
                                'measurements': measurements, 'cuda_error': error})
        print('ROUND', T, round_index, json.dumps(shape['rounds'][-1]), flush=True)
    valid = [entry for entry in shape['rounds'] if entry['valid']]
    if len(valid) >= 3:
        shape['valid_rounds'] = len(valid)
        for label in ('c010', 'n192'):
            shape[f'{label}_median_of_round_medians_ms'] = statistics.median(
                r['measurements'][label]['median_ms'] for r in valid)
        shape['n192_over_c010_time_ratio'] = (shape['n192_median_of_round_medians_ms']
                                               / shape['c010_median_of_round_medians_ms'])
    else:
        shape['valid_rounds'] = len(valid)
    result['shapes'].append(shape)
    del models, functions, inputs, first, packed, flush
    import gc
    gc.collect()
    torch.cuda.empty_cache()

valid_shapes = [shape for shape in result['shapes'] if shape['valid_rounds'] >= 3]
result['timing_samples_per_implementation'] = sum(
    len(entry['measurements'][label]['samples_ms'])
    for shape in result['shapes'] for entry in shape['rounds'] for label in ('c010', 'n192')) // 2
assert result['timing_samples_per_implementation'] == 450
if len(valid_shapes) == 6:
    ratio = math.exp(sum(math.log(shape['n192_over_c010_time_ratio']) for shape in valid_shapes) / 6)
    result['six_shape_candidate_over_baseline_gmean_ratio'] = ratio
    result['H34_decision'] = ('admit_native54_memcheck_audits_only' if ratio <= 0.95
                              else 'reject' if ratio > 1.05 else 'inconclusive_insufficient')
    result['status'] = 'completed'
else:
    result['H34_decision'] = 'failed_invalid_clocks'
    result['status'] = 'failed'
result['timestamp_utc'] = datetime.now(timezone.utc).isoformat()
(run / 'paired-timing-result-v1.json').write_text(json.dumps(result, indent=2) + '\n')
print('SUMMARY', result['status'], result.get('six_shape_candidate_over_baseline_gmean_ratio'),
      result['H34_decision'], flush=True)

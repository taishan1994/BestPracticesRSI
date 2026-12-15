"""Real N192 reference-matched boundary and cache gate; no timing.

The next experiment is preregistered in diagnosis-before.md, gate 5. The
unchanged official stress context and check_correctness decide every numeric case.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

run = Path(__file__).resolve().parent
project = run.parents[1]
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
build = run / 'build-n192-sm120-v1'
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'

sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
required_hashes = {
    'moe_fused_silu.cu': 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726',
    'solution.py': 'e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
    'check.py': 'eceb80649132c1c4d118593c66877e9809a7a76d92dd3486241b1a1900e98bc2',
    'benchmark.py': 'b25886a58ec30324fd792f8ec2029e4d55e5246cfa09ed50c7b35362dad5609d',
    'problem.yaml': '72e8b4986a7a5e2a94605d6410876e31fa2fd1b82e44100617f51bedd7fe8516',
    'shapes.py': '62984536e02bf78490bcbafad9f1a6543844fc4ac579d3a58ca24b147bed4fa9',
}
for name, expected in required_hashes.items():
    assert sha(problem / name) == expected, name

static = json.loads((run / 'resource-audit-v1.json').read_text())
assert static['r061_static_resource_gate'] is True
assert static['forward_count'] == 0 and static['official_peak_fraction'] is None
assert sha(build / 'moe_fused_silu.cuda.o') == static['object_sha256']
assert sha(build / 'glm52_moe_n192_prototype.so') == static['extension_sha256']
build_result = json.loads((run / 'build-result-v1.json').read_text())
assert build_result['forward_count'] == 0 and build_result['compile_attempt_count'] == 1
assert not (run / 'unit-result-v1.json').exists()

import torch
import yaml
expected_uuid = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ['CUDA_VISIBLE_DEVICES'] == expected_uuid
assert os.environ.get('KBH_NUMERIC_STRESS', '1') == '1'
assert torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert str(props.uuid) == expected_uuid.removeprefix('GPU-')
assert torch.cuda.get_device_name(0).startswith('NVIDIA RTX PRO 6000 Blackwell')
assert (props.major, props.minor) == (12, 0)
assert props.multi_processor_count == 188
device = torch.device('cuda:0')

sys.path.insert(0, str(project / 'benchmarks/src'))
from eval.correctness import check_correctness
from eval.numeric_stress import numeric_stress_cases, numeric_stress_context, tolerance_for_case

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

reference = load('r061_unchanged_reference', problem / 'reference.py')
solution = load('r061_frozen_n192_solution', problem / 'solution.py')
assert Path(solution._ext.__file__).resolve() == (build / 'glm52_moe_n192_prototype.so').resolve()
meta = yaml.safe_load((problem / 'problem.yaml').read_text())
tolerance = meta.get('tolerance') or None
cases = numeric_stress_cases(meta['name'])
assert [case.name for case in cases] == ['nominal', 'small_hidden', 'large_hidden']
init = [4096, 256, 8, 1, 4096, 2048]
reference.T = init[0]
# The CPU reference is never substituted for or compared against website traces.
ref = reference.Model(*init).to(device).eval()
sol = solution.Model(*init).to(device).eval()
sol.load_state_dict(ref.state_dict(), strict=True)
records = []
solution_forward_count = 0
started = time.monotonic()
status = 'incomplete'

def compare(ref_out, sol_out, case):
    assert sol_out.shape == ref_out.shape == (current_t, 4096)
    assert sol_out.dtype == ref_out.dtype == torch.bfloat16
    assert sol_out.device == ref_out.device == device
    assert torch.isfinite(sol_out).all().item()
    ok, msg = check_correctness(
        ref_out.float(), sol_out.float(), dtype=torch.bfloat16,
        override=tolerance_for_case(tolerance, case))
    assert ok, msg
    return {'shape': [current_t, 4096], 'dtype': str(sol_out.dtype),
            'output_finite': True, 'tolerance': tolerance_for_case(tolerance, case),
            'check_correctness_pass': True,
            'max_abs_error': (ref_out.float() - sol_out.float()).abs().max().item()}

def make_inputs(t, seed):
    reference.T, sol.T = t, t
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return [x.to(device) for x in reference.get_inputs()]

def record_case(t, seed, case, base, alter=None):
    global current_t, solution_forward_count
    current_t = t
    active = int(base[1].unique().numel())
    if alter == 'zero_negative_duplicate_inactive':
        with torch.no_grad():
            base[0][0].zero_()
            if t > 1:
                base[0][1].fill_(-0.125)
            base[1].fill_(7)  # Every row duplicates one route eight times; 255 experts are inactive.
        active = int(base[1].unique().numel())
    with numeric_stress_context(ref, sol, base, case) as inputs:
        with torch.no_grad():
            ref_out = ref(*inputs)
            sol_out = sol(*inputs)
            solution_forward_count += 1
        result = compare(ref_out, sol_out, case)
    result.update({'kind': 'reference_matched_numeric_case', 'T': t, 'seed': seed,
                   'stress': case.name, 'route_alteration': alter,
                   'unique_routed_experts': active, 'inactive_routed_experts': 256 - active,
                   'top_k_per_token': 8, 'routed_work_rows': t * 8,
                   't1_zero_padded_rows_counted_as_work': 0,
                   'elapsed_wall_seconds': time.monotonic() - started})
    records.append(result)
    print('CASE PASS', json.dumps(result), flush=True)

try:
    for t in [1, 2, 127, 128, 129, 191, 192, 193, 511, 512, 1000, 4096, 4127]:
        for seed in [42, 123, 456]:
            base = make_inputs(t, seed)
            for case in cases:
                record_case(t, seed, case, base)

    # Forced boundary with explicit zeros/negatives, all-duplicate routes and 255 inactive experts.
    for t in [1, 127, 193, 4127]:
        record_case(t, 987, cases[0], make_inputs(t, 987),
                    'zero_negative_duplicate_inactive')

    current_t = 193
    base = make_inputs(current_t, 1776)
    with torch.no_grad():
        base[0][0].zero_()
        base[0][1].fill_(-0.25)
        base[1].copy_(torch.arange(current_t, device=device)[:, None] % 8)
        ref_before = ref(*base)
        first = sol(*base)
        solution_forward_count += 1
        first_snapshot = first.clone()
        compare(ref_before, first, cases[0])
        first.fill_(float('nan'))
        second = sol(*base)
        solution_forward_count += 1
        assert torch.isnan(first).all().item()
        assert second.data_ptr() != first.data_ptr()
        records.append({'kind': 'fresh_output_and_prior_output_preservation', 'T': current_t,
                        'new_storage': True, 'poisoned_prior_output_unchanged': True,
                        **compare(ref_before, second, cases[0])})
        second_snapshot = second.clone()
        # Change the OWN parameter storage, not a private packed cache pointer.
        for model in (ref, sol):
            model.w1_routed[7, 0, 0].add_(0.125)
            model.w2_routed[7, 0, 0].sub_(0.125)
            model.w1_shared[0, 0, 0].add_(0.125)
            model.w2_shared[0, 0, 0].sub_(0.125)
        ref_after_version = ref(*base)
        after_version = sol(*base)
        solution_forward_count += 1
        assert torch.equal(second, second_snapshot), 'Earlier output overwritten after weight mutation'
        records.append({'kind': 'parameter_version_invalidation', 'T': current_t,
                        'earlier_output_preserved': True,
                        **compare(ref_after_version, after_version, cases[0])})
        # A genuinely new Parameter storage address is distinct from mere version updates.
        ref.w1_shared = torch.nn.Parameter(ref.w1_shared.detach().clone())
        sol.w1_shared = torch.nn.Parameter(sol.w1_shared.detach().clone())
        ref_after_address = ref(*base)
        after_address = sol(*base)
        solution_forward_count += 1
        records.append({'kind': 'new_weight_address_invalidation', 'T': current_t,
                        **compare(ref_after_address, after_address, cases[0])})
        sol.load_state_dict(ref.state_dict(), strict=True)
        ref_after_load = ref(*base)
        after_load = sol(*base)
        solution_forward_count += 1
        records.append({'kind': 'load_state_dict_invalidation', 'T': current_t,
                        **compare(ref_after_load, after_load, cases[0])})
        sol.to(device)
        ref_after_apply = ref(*base)
        after_apply = sol(*base)
        solution_forward_count += 1
        records.append({'kind': 'module_apply_invalidation', 'T': current_t,
                        **compare(ref_after_apply, after_apply, cases[0])})
        preserved = second_snapshot.clone()
        for t in [1, 127, 193, 1]:
            current_t = t
            alternate = make_inputs(t, t + 2026)
            alternate_output = sol(*alternate)
            solution_forward_count += 1
            records.append({'kind': 'same_model_workspace_switch', 'T': t,
                            **compare(ref(*alternate), alternate_output, cases[0])})
        assert torch.equal(second, preserved)
        assert torch.equal(first, first_snapshot) is False
    status = 'passed'
except BaseException:
    status = 'failed'
    traceback.print_exc()
    raise
finally:
    summary = {
        'kind': 'r061_n192_real_numeric_and_cache_gate',
        'driver_sha256': sha(Path(__file__).resolve()),
        'uuid': expected_uuid, 'device_name': torch.cuda.get_device_name(0),
        'device_capability': [props.major, props.minor], 'sm_count': props.multi_processor_count,
        'static_source_object_sha256': static['object_sha256'],
        'source_sha256': required_hashes, 'extension_sha256': static['extension_sha256'],
        'status': status, 'records': records,
        'forward_count': solution_forward_count,
        'reference_matched_pass_count': sum(r.get('check_correctness_pass', False) for r in records),
        'elapsed_wall_seconds': time.monotonic() - started,
        'timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
        'interpretation': 'Real module forwards at full H/I/top_k; not timing, official check or official score.',
    }
    (run / 'unit-result-v1.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY', status, len(records), summary['reference_matched_pass_count'], flush=True)

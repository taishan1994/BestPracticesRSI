"""Validate and register the completed R071 CPU-visible evidence; no CUDA imports."""
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import difflib
import hashlib
import json

run = Path(__file__).resolve().parent
project = run.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def load(name):
    return json.loads((run / name).read_text())

raw = load('paired-result-v1.json')
analysis = load('paired-analysis-v1.json')
summary = load('paired-completion-v1.json')
stage = load('direct-so-staging-v1.json')
preparation = load('preparation-v2.json')
failure_v1 = load('host-preparation-failure-v1.json')
launcher = load('paired-v1.log.launcher.json')

assert raw['comparison_tool_sha256'] == preparation['comparison_tool_sha256'] == '1f9f46210ac16f67d399365d47090e8b23b1a30e63857d9a9e8599b7be7e400f'
assert raw['device_uuid'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert tuple(raw['init_args']) == (512, 256, 8, 1, 4096, 2048)
assert analysis['raw_comparison_sha256'] == sha(run / 'paired-result-v1.json')
assert analysis['all_six_shapes_present']
assert analysis['observed_shapes'] == [4096, 4127, 1, 8192, 512, 1000]
assert analysis['raw_timing_samples'] == 900
assert Counter(item['name'] for shape in raw['shapes'] for item in shape['telemetry']) == {
    'baseline': 450, 'candidate': 450}
assert summary['child_exit_code'] == launcher['exit_code'] == 0
assert summary['direct_so_staging_result_exists']
assert [item['T'] for item in analysis['shapes']] == analysis['observed_shapes']
assert [item['compatible_rounds'] for item in analysis['shapes']] == [2, 4, 5, 0, 5, 5]
ratios = {item['T']: item['geometric_mean_eligible_round_ratio'] for item in analysis['shapes']}
assert ratios[4096] is None and ratios[8192] is None
assert ratios[1] > 1.0
assert all(ratios[t] < 1.0 for t in (4127, 512, 1000))
assert sum(item['compatible_rounds'] for item in analysis['shapes']) == 21
assert sum(item['incompatible_rounds_retained'] for item in analysis['shapes']) == 9
assert analysis['geometric_mean_of_six_per_shape_geometric_means'] is None
for shape in raw['shapes']:
    assert shape['seed'] == 2026
    assert len(shape['rounds']) == 5 and len(shape['telemetry']) == 150
    assert all(item['passed'] for item in shape['candidate_checks'])
for shape in analysis['shapes']:
    for entry in shape['rounds']:
        if entry['compatible']:
            assert entry['clocks_sm_memory'] == [[2422, 12481]]
            assert entry['event_states'] == ['0x0000000000000000']
assert stage['stage_sha256'] == sha(run / 'direct_so_compare_stage_v1.py') == preparation['direct_so_stage_sha256']
assert stage['masked_device_count'] == 1
assert (stage['major'], stage['minor'], stage['multi_processor_count']) == (12, 0, 188)
assert stage['physical_uuid'] == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert [request['name'] for request in stage['requests']] == [
    'glm52_moe_c010_device_groups_lda', 'glm52_moe_n64_prototype']
assert len({request['direct_so_sha256'] for request in stage['requests']}) == 2
assert failure_v1['c010_forward_calls'] == failure_v1['n64_forward_calls'] == 0
assert failure_v1['cuda_event_timing_samples'] == 0
assert 'do not wait for an existing C010 JIT lock' in (run / 'preparation-v1.log').read_text()
assert (run / 'preparation-v2.log.launcher.json').exists()

expected_identity = {
    'baseline_solution.py': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
    'cuda_baseline.cu': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'candidate_solution.py': '747f024c9e68734f2212a7a8f69a3a896cd7b25b85f0304b01841ed777c834ca',
    'cuda_candidate.cu': '2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba',
}
base = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
candidate = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
assert sha(base / 'solution.py') == expected_identity['baseline_solution.py']
assert sha(candidate / 'solution.py') == expected_identity['candidate_solution.py']
assert sha(base / 'moe_fused_silu.cu') == expected_identity['cuda_baseline.cu']
assert sha(candidate / 'moe_fused_silu.cu') == expected_identity['cuda_candidate.cu']
assert sha(base / 'reference.py') == sha(candidate / 'reference.py') == '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9'
assert sha(project / 'runs/r027-c010-device-groups-lda/build-local/moe_fused_silu.cuda.o') == '3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f'
assert sha(project / 'runs/r068-n64-local-admission/build-n64-sm120-v1/moe_fused_silu.cuda.o') == '92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e'
for request, expected_hash in zip(stage['requests'], [
        '4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6',
        '7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c']):
    assert sha(project / request['direct_so_path'].removeprefix(str(project) + '/')) == expected_hash == request['direct_so_sha256']
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'

if not (run / 'driver-v1-v2.diff').exists():
    (run / 'driver-v1-v2.diff').write_text(''.join(difflib.unified_diff(
        (run / 'guard_and_run_paired_v1.py').read_text().splitlines(keepends=True),
        (run / 'guard_and_run_paired_v2.py').read_text().splitlines(keepends=True),
        fromfile='guard_and_run_paired_v1.py', tofile='guard_and_run_paired_v2.py')))
closure = {
    'kind': 'r071_local_pair_completed_and_independently_verified',
    'closed_at_utc': datetime.now(timezone.utc).isoformat(),
    'child_exit_code': 0,
    'actual_shapes': [4096, 4127, 1, 8192, 512, 1000],
    'warmup_calls_per_model_per_shape': 10,
    'planned_and_observed_rounds_per_shape': 5,
    'samples_per_model_per_round': 15,
    'local_cuda_event_samples': 900,
    'local_forward_counts': {'C010': 516, 'N64': 516, 'ordinary_reference': 6},
    'local_forward_count_explanation': 'Per model: 450 timed + 60 warmup + 6 nominal.',
    'nominal_correctness_passed_for_both_models_at_all_six_shapes': True,
    'nominal_max_abs_by_shape': {item['shape']: max(check['max_abs'] for check in item['candidate_checks'])
                                for item in raw['shapes']},
    'compatible_rounds_by_shape': {item['T']: item['compatible_rounds']
                                      for item in analysis['shapes']},
    'retained_local_C010_over_N64_ratios_by_shape': ratios,
    'fully_incompatible_shape_rounds_retained': {4096: 3, 4127: 1, 8192: 5, 1: 0, 512: 0, 1000: 0},
    'sufficiently_admitted_shapes': [4127, 1, 512, 1000],
    'inconclusive_shapes': [4096, 8192],
    'overall_six_shape_ratio': None,
    'decision': 'Do not promote N64 as a broadly faster C010 replacement; no justified selector/hybrid from this run.',
    'official_benchmark_invoked': False,
    'official_formal_timing_samples': 0,
    'official_peak_fraction': None,
    'official_best_still_C010': 0.0967,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'C011_created': False,
    'n192_executed': False,
    'v1_zero_cuda_failure_preserved': True,
    'pre_manifest_keyerror_preserved': 'close-r071-v1.py used T instead of raw shape; CPU-only KeyError before completion/manifest output, new v2 closure driver retained; no GPU or timing retry.',
    'c010_lock_read_wait_delete_or_modify_by_v2_staging': False,
    'original_python_wrappers_and_comparison_timing_logic_unchanged': True,
    'direct_SO_only_import_time_adapter': True,
    'clock_brackets_not_continuous_frequency_certification': True,
    'dynamic_bandwidth_l2_stall_or_achieved_occupancy_measured': False,
    'knowledge_refs': [], 'knowledge_uses': [],
}
assert not (run / 'paired-completion-v2.json').exists()
(run / 'paired-completion-v2.json').write_text(json.dumps(closure, indent=2, ensure_ascii=False) + '\n')

external = [
    base / 'solution.py', base / 'moe_fused_silu.cu', base / 'reference.py',
    candidate / 'solution.py', candidate / 'moe_fused_silu.cu', candidate / 'reference.py',
    project / 'runs/r027-c010-device-groups-lda/build-local/moe_fused_silu.cuda.o',
    project / 'runs/r027-c010-device-groups-lda/build-local/glm52_moe_c010_device_groups_lda.so',
    project / 'runs/r068-n64-local-admission/build-n64-sm120-v1/moe_fused_silu.cuda.o',
    project / 'runs/r068-n64-local-admission/build-n64-sm120-v1/glm52_moe_n64_prototype.so',
    project / 'runs/r068-n64-local-admission/resource-audit-v1.json',
    project / 'runs/r069-n64-native-and-state-gates/evidence-manifest-v1.json',
    project / 'runs/r070-n64-memcheck/evidence-manifest-v1.json',
    project / 'observability/iterations/round-070-n64-eight-case-memcheck-01.json',
    project / 'observability/trajectory.json',
    project / 'benchmarks/tools/compare_moe.py',
]
artifacts = []
for path in sorted(run.iterdir()):
    if path.is_file() and path.name not in {
        'evidence-manifest-v1.json',
        'close-r071-v1.log', 'close-r071-v1.log.launcher.json',
        'close-r071-v2.log', 'close-r071-v2.log.launcher.json'}:
        artifacts.append({'path': str(path.relative_to(project)), 'sha256': sha(path)})
for path in external:
    assert path.is_file()
    artifacts.append({'path': str(path.relative_to(project)), 'sha256': sha(path)})
manifest = {
    'kind': 'r071_local_n64_c010_paired_evidence_manifest',
    'registered_at_utc': datetime.now(timezone.utc).isoformat(),
    'outcome': 'completed one bounded local diagnostic; all six nominal checks passed; 900 timed calls; N64 not promoted',
    'artifact_count': len(artifacts), 'artifacts': artifacts,
    'layout_links': {name: str((run / 'frozen-import-layout-v2' / name).resolve())
                     for name in ('baseline', 'candidate')},
    'lock_policy': 'v1 stopped before CUDA on pre-existing C010 lock; v2 does not load through JIT; no lock read/wait/delete/modify by v2',
    'official_trajectory_sha256': closure['official_trajectory_sha256'],
    'official_peak_fraction': None, 'C011_created': False,
    'excluded_manifest_self_and_close_logs_until_finalization': True,
    'knowledge_refs': [], 'knowledge_uses': [],
}
assert not (run / 'evidence-manifest-v1.json').exists()
(run / 'evidence-manifest-v1.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({
    'status': closure['kind'], 'raw_samples': 900,
    'compatible_rounds': 21, 'ineligible_rounds_retained': 9,
    'retained_ratios': ratios, 'inconclusive_shapes': [4096, 8192],
    'overall_ratio': None, 'decision': closure['decision'],
    'artifact_count': len(artifacts), 'official_peak_fraction': None,
    'manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
}, indent=2, ensure_ascii=False))

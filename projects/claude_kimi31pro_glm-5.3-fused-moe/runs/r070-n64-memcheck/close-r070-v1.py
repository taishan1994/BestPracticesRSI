"""Seal actual N64 eight-case direct-SO memcheck; zero timing and no official point."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
sys.path.insert(0, str(root))
from dashboard.model import validate_record
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r070-n64-memcheck'
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
r069 = project / 'runs/r069-n64-native-and-state-gates'
build = project / 'runs/r068-n64-local-admission/build-n64-sm120-v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
trajectory_sha = 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
result = json.loads((run / 'memcheck-result-v2.json').read_text())
launcher = json.loads((run / 'memcheck-v2.log.launcher.json').read_text())
raw = (run / 'memcheck-v2.log').read_text()
control = json.loads((run / 'input-preparation-control-v1.json').read_text())
preparation = json.loads((run / 'host-preparation-v2.json').read_text())

assert result['n64_so_loaded_directly'] == str(build / 'glm52_moe_n64_prototype.so')
assert result['actual_n64_forward_count'] == 8 and result['actual_n192_forward_count'] == 0
assert result['reference_forward_count'] == 0
assert result['python_cache_wrapper_tested'] is False
assert result['prior_r069_python_wrapper_gate_passed'] is True
assert result['planned_t'] == [1, 63, 64, 65, 127, 128, 129, 8192]
cases = result['completed_cases']
assert [case['T'] for case in cases] == result['planned_t']
for case in cases:
    t = case['T']
    assert case['real_token_count'] == t
    assert case['routed_input_slots'] == t * 8 and case['shared_expert_slots'] == t
    assert case['input_shapes'] == [[t, 4096], [t, 8], [t, 8]]
    assert case['output_shape'] == [t, 4096] and case['output_dtype'] == 'torch.bfloat16'
    assert case['finite_elements'] == case['output_elements'] == t * 4096
    assert case['output_all_finite'] and case['cuda_synchronized_after_forward']
    assert case['workspace_poison_byte'] == 255
    assert case['workspace_poison_verified_before_forward'] is True
    assert case['eight_distinct_expert_ids_per_token_assumed'] is False
    assert case['all_expert_ids_retained_including_repeats'] is True
assert cases[1]['input_expert_ids_unique'] == 213
assert result['workspace_allocations_retained_through_all_cases'] == 8
assert result['route_ids_filtered_or_deduplicated'] is False
assert result['weight_initialization']['shapes'] == {
    'w1_routed': [256, 4096, 4096], 'w2_routed': [256, 4096, 2048],
    'w1_shared': [1, 4096, 4096], 'w2_shared': [1, 4096, 2048]}
assert result['sanitizer_exit_verified'] is None
assert result['raw_zero_error_summary_verified'] is None
assert launcher['exit_code'] == 0
assert launcher['command'][:4] == ['/usr/local/cuda-13.2/bin/compute-sanitizer', '--tool', 'memcheck', '--error-exitcode=99']
assert launcher['command'][-1] == str(run / 'memcheck_n64_v2.py')
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == result['device_uuid'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert result['compute_capability'] == [12, 0] and result['multi_processor_count'] == 188
assert raw.count('ERROR SUMMARY: 0 errors') == 1
assert raw.splitlines()[-1] == '========= ERROR SUMMARY: 0 errors'
assert [line for line in raw.splitlines() if line.startswith('=========')] == [
    '========= COMPUTE-SANITIZER', '========= ERROR SUMMARY: 0 errors']
starts = [line for line in raw.splitlines() if line.startswith('START_MEMCHECK_CASE ')]
ends = [line for line in raw.splitlines() if line.startswith('END_MEMCHECK_CASE ')]
assert [line.split(':')[0] for line in starts] == [f'START_MEMCHECK_CASE {index}' for index in range(8)]
assert [line.split(':')[0] for line in ends] == [f'END_MEMCHECK_CASE {index}' for index in range(8)]
assert 'EIGHT_N64_FORWARDS_COMPLETE' in raw
assert control['cuda_executed'] is False
assert len(control['cases']) == 8
assert control['cases'][1]['unique_expert_id_values_across_all_slots'] == 213
assert control['no_routes_filtered_no_seeds_changed_no_input_deduplication'] is True
assert (control['cases'][1]['input_shapes'] == cases[1]['input_shapes'])
assert preparation['prepared_v2_driver_sha256'] == result['driver_sha256'] == sha(run / 'memcheck_n64_v2.py')
assert preparation['v2_cuda_executed'] is False
assert preparation['driver_v1_v2_diff_sha256'] == sha(run / 'driver-v1-v2.diff')
assert preparation['cpu_control_sha256'] == sha(run / 'input-preparation-control-v1.json')
previous = result['previous_v1_attempt']
assert previous['actual_n64_forward_count'] == 1
assert previous['candidate_memory_fault_established'] is False
assert previous['candidate_numerical_failure_established'] is False
assert previous['raw_sanitizer_summary'] == '1 error'
assert json.loads((run / 'memcheck-v1.log.launcher.json').read_text())['exit_code'] == 99
assert not (run / 'memcheck-result-v1.json').exists()
assert sha(run / 'memcheck-v1.log') == previous['raw_log_sha256']
assert sha(run / 'memcheck-v1.log.launcher.json') == previous['launcher_sha256']

fixed_paths = {
    'source/cuda': problem / 'moe_fused_silu.cu',
    'source/solution': problem / 'solution.py',
    'source/reference': problem / 'reference.py',
    'source/check': problem / 'check.py',
    'source/benchmark': problem / 'benchmark.py',
    'source/shapes': problem / 'shapes.py',
    'source/problem_yaml': problem / 'problem.yaml',
    'object': build / 'moe_fused_silu.cuda.o',
    'extension': build / 'glm52_moe_n64_prototype.so',
}
for name, digest in result['source_sha256'].items():
    assert sha(problem / name) == digest
assert sha(fixed_paths['object']) == result['object_sha256'] == '92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e'
assert sha(fixed_paths['extension']) == result['extension_sha256'] == '7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c'
assert sha(project / 'observability/trajectory.json') == trajectory_sha
assert sha(r069 / 'evidence-manifest-v1.json') == 'eeaa5222e32be3c0858c39adb6c9b623e7a98d7c4f73b7413d02448feba2a634'
assert result['formal_timing_samples'] == 0 and result['timing_admitted'] is False
assert result['official_benchmark_invoked'] is False
assert result['candidate_created'] is False and result['official_peak_fraction'] is None

manifest_path = run / 'evidence-manifest-v1.json'
iteration_path = run / 'dashboard-r070-v1.json'
observation_path = project / 'observability/iterations/round-070-n64-eight-case-memcheck-01.json'
after_path = run / 'diagnosis-after.md'
assert not manifest_path.exists() and not iteration_path.exists()
assert not observation_path.exists() and not after_path.exists()
after_path.write_text('''# R070 closeout: independent N64 direct-SO memcheck passes eight cases

## Actual result

The same hash-pinned N64 SO passed eight real direct-SO forward executions under
`compute-sanitizer --tool memcheck --error-exitcode=99`, at
**T=1, 63, 64, 65, 127, 128, 129, 8192**. Every returned BF16 [T,4096] output was finite,
every workspace was independently poisoned to 0xFF and retained through the fixture, and
raw output ends with `ERROR SUMMARY: 0 errors`. The outer launcher exit is 0, on fixed
physical GPU6 masked to ordinal 0, SM120/188 SM. The actual N64 driver SHA256 is
88aa5e8dc290cafecb36c47e09b25c19491868f4e48c7edebd8927c3d095e1ba. The SO remains
7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c.

The reference module supplied full genuine parameters and unchanged input generation only;
its forward was not executed. These eight cases are memory-safety/finite-output checks,
not eight new reference comparisons. Earlier native54 and nine Python-wrapper route/state
checks remain R069 evidence. Direct-SO memcheck is not misrepresented as a cache-wrapper
memcheck. No timing sample, official benchmark, score or candidate was produced.

## Retained invalid host attempt and correction

The v1 attempt completed one T=1 forward, then aborted before T=63 forward on an additional
`8*T` all-distinct expert-ID assertion. The unmodified reference CPU generator at T=63
actually has 213 unique integer IDs across 504 slots. Two CPU-only controls failed on the
same all-distinct premise; neither ran N64. The final persisted CPU control validated all
planned shapes and retained every original route, including repeats, at unchanged seed 42.
No IDs were filtered or deduplicated. The raw v1 sanitizer log (`1 error` with
`Target application returned an error`) is a host driver failure, not a proven N64 memory
fault or a claimed clean partial result. The v2 driver uses unchanged input tensors generated
on CPU and transferred to CUDA, exactly matching the native checker's transfer boundary.
The candidate source and compiled object never changed. This phase executed nine N64
forwards in total (one incomplete v1 attempt plus the complete new v2 fixture); no candidate
failure was retried for a favorable timing result.

## Five-direction boundary

Compute: R069 still supplies full numerical correctness; this round adds memory coverage of
64-token boundaries, adjacent tails and full T=8192 with real routing slots and shared expert.
Memory/layout: zero memcheck errors for the eight actual cases; no bandwidth, L2 or dynamic
occupancy measurement. Scheduling: TB_N=64 remains the sole candidate tile change, with no
inferred speedup or achieved occupancy claim. Overlap: no new streams or overlap mechanism.
Communication/ownership: caller workspaces were explicit, poisoned and retained; direct-SO
fixture does not establish cache-wrapper memory behavior beyond previously registered audits.

Memory-safety is a gate, not a performance result. Ranked per-shape matched-clock timing,
AB/BA and all-sample preservation would require a separately satisfied admission; none was
executed here. N191/N192 remains frozen and no N192 diagnostic was run. No C011 or trajectory
point was created. Official best remains 0.0967, not strictly above 0.1440 or 0.1500.
`knowledge_uses=[]`; no other-model/website optimization trace, evaluator modification,
commit or push.
''')

manifest = {
    'kind': 'r070_n64_eight_case_direct_so_memcheck_passed_no_timing',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 70,
    'prior_r069_manifest_sha256': sha(r069 / 'evidence-manifest-v1.json'),
    'device_uuid': result['device_uuid'],
    'object_sha256': result['object_sha256'], 'extension_sha256': result['extension_sha256'],
    'executed_memcheck_driver_sha256': result['driver_sha256'],
    'executed_closure_script_sha256': sha(Path(__file__).resolve()),
    'completed_direct_so_case_count': 8, 'completed_direct_so_T': result['planned_t'],
    'actual_n64_forwards_v2_complete_fixture': 8,
    'actual_n64_forwards_invalid_v1_attempt': 1,
    'actual_n64_forwards_total_this_round': 9,
    'new_reference_comparison_count': 0,
    'memory_safety_executed': True,
    'memory_safety_admitted_current_direct_so_fixture': True,
    'python_cache_wrapper_memcheck_executed': False,
    'sanitizer': 'compute-sanitizer 2026.1.0.0 --tool memcheck --error-exitcode=99',
    'sanitizer_exit_code': launcher['exit_code'], 'raw_error_summary': '0 errors',
    'workspace_allocations_poisoned': 8, 'workspace_allocations_retained_until_teardown': 8,
    'official_trajectory_sha256': trajectory_sha,
    'formal_timing_samples': 0, 'timing_admitted': False,
    'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [],
}
records_paths = {
    **fixed_paths,
    'r070/diagnosis_before': run / 'diagnosis-before.md',
    'r070/diagnosis_after': after_path,
    'r070/host_preparation_v1': run / 'host-preparation-v1.json',
    'r070/host_input_correction': run / 'host-preparation-v2.md',
    'r070/host_preparation_v2': run / 'host-preparation-v2.json',
    'r070/driver_v1_invalid_fixture': run / 'memcheck_n64_v1.py',
    'r070/driver_v2_executed': run / 'memcheck_n64_v2.py',
    'r070/driver_diff': run / 'driver-v1-v2.diff',
    'r070/complete_memcheck_result': run / 'memcheck-result-v2.json',
    'r070/complete_memcheck_raw_log': run / 'memcheck-v2.log',
    'r070/complete_memcheck_launcher': run / 'memcheck-v2.log.launcher.json',
    'r070/v1_attempt_classification': run / 'v1-attempt-classification.json',
    'r070/invalid_v1_raw_log': run / 'memcheck-v1.log',
    'r070/invalid_v1_launcher': run / 'memcheck-v1.log.launcher.json',
    'r070/input_control_driver': run / 'prepare_input_control_v1.py',
    'r070/input_control_result': run / 'input-preparation-control-v1.json',
    'r070/input_control_raw_log': run / 'input-preparation-control-v1.log',
    'r070/input_control_launcher': run / 'input-preparation-control-v1.log.launcher.json',
    'r068/resource_audit': project / 'runs/r068-n64-local-admission/resource-audit-v1.json',
    'r068/source_diff': project / 'runs/r068-n64-local-admission/source-diff-v1.txt',
    'r069/manifest': r069 / 'evidence-manifest-v1.json',
    'r069/gate_result': r069 / 'gate-result-v2.json',
    'r069/observation': project / 'observability/iterations/round-069-n64-native54-and-nine-audits-01.json',
}
manifest['artifact_sha256'] = {
    name: {'path': str(path.relative_to(root)), 'sha256': sha(path)}
    for name, path in records_paths.items()}
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')

record = {
    'schema_version': 1, 'id': observation_path.stem, 'project': str(project.relative_to(root)),
    'round': 70, 'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N64八个真实forward的memcheck零错误，仍未测试速度',
    'summary': '同一N64 SO直接加载并显式使用真实packed BF16权重、八routed slots+shared及0xFF poisoned caller workspace；T=1/63/64/65/127/128/129/8192八例全完成，输出finite，raw ERROR SUMMARY=0 errors与launcher exit 0。保留v1因错误distinct-ID断言而提前终止，并用未修改CPU get_inputs验证/保留重复路由。数值native54和九audit仍由R069提供，本轮无reference比较、timing或官方分数。',
    'workload': '固定GPU6 mask ordinal0、SM120/188 SMs；CUDA13.2 compute-sanitizer 2026.1.0.0 --tool memcheck --error-exitcode=99。每T一次真实direct N64 forward，全H/I/E/top-k/shared，真实seed42 CPU原始输入（包括重复expert IDs）转CUDA，seed2026完整真实权重；八工作区均保留至teardown。无N192 forward、无benchmark或CUDA timing。',
    'status': 'observed', 'comparison_key': None,
    'baseline_id': 'round-069-n64-native54-and-nine-audits-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'N64 current direct-SO fixture现在具备独立memory-safety准入；不是candidate creation、不是C011、不是cache-wrapper memcheck或速度通过。全部原始错误/中断/输入控制保留，官方trajectory不增加。任何下一阶段的matched-clock逐shape A/B、至少三轮AB/BA和全样本保存仍需独立满足准入，未在本轮实施。',
    'limitations': 'Memcheck只覆盖实际八例，finite检查不等于reference比较。本轮九个N64 forwards（v1一次+v2八次）；v1工具error来自第二次forward前的driver exception，不能算作N64内存错误或干净全通过。Python cache wrapper未在本次sanitizer中测试，只能沿用R069独立native/state证据。无动态bandwidth/L2/stall/achieved occupancy；launcher秒数不是kernel表现。无timing、无官方peak_fraction，official best仍0.0967，未超过0.1440/0.1500。N192仍冻结。knowledge_uses为空，无其他模型trace/未授权commit/push。',
    'stages': [{'name': 'preregistered_cpu_syntax_and_object_identity_guards', 'status': 'completed'},
               {'name': 'invalid_v1_distinct_id_assumption_one_forward_then_host_abort', 'status': 'failed'},
               {'name': 'cpu_only_unmodified_input_control_preserving_duplicate_routes', 'status': 'completed'},
               {'name': 'corrected_v2_eight_direct_so_forward_memcheck', 'status': 'completed'},
               {'name': 'raw_zero_errors_and_parent_exit_zero_verified', 'status': 'completed'},
               {'name': 'timing_benchmark_candidate_and_trajectory', 'status': 'skipped'}],
    'evidence': [str(path.relative_to(root)) for path in [manifest_path, *records_paths.values(),
                 run / 'close-r070-v1.py', run / 'close-r070-v1.log', run / 'close-r070-v1.log.launcher.json']],
    'hypothesis': 'N64降低低route-count expert padding可能改善部分shape，但大expert可能增加tile/reload；memory零错误仅排除本fixture内存问题，不判断这一性能取舍。后续需独立准入后的同clock逐shape C010/N64 A/B实测，而不能按静态padding制造成绩。',
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': trajectory_sha,
    'evidence_manifest_sha256': sha(manifest_path),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
validate_record(record, 'iteration', root)
iteration_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 70, 'completed_v2_cases': 8,
                  'actual_n64_forwards_total_this_round': 9,
                  'memory_safety_admitted_current_direct_so_fixture': True,
                  'raw_error_summary': '0 errors', 'launcher_exit_code': 0,
                  'timing_samples': 0, 'candidate_created': False,
                  'manifest_sha256': sha(manifest_path),
                  'dashboard_input_sha256': sha(iteration_path),
                  'schema_validation': 'passed'}, indent=2))

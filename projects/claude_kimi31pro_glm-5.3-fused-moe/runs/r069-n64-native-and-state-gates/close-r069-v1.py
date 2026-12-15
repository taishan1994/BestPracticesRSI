"""Seal the actual N64 native54 and independent audit result, no new GPU work."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
sys.path.insert(0, str(root))
from dashboard.model import validate_record
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r069-n64-native-and-state-gates'
prior = project / 'runs/r068-n64-local-admission'
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
build = prior / 'build-n64-sm120-v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((run / 'gate-result-v2.json').read_text())
assert r['status'] == 'native_and_state_gates_passed_no_timing'
assert r['native_check_passed'] and r['independent_audit_passed']
assert r['native_case_count'] == 54 and r['independent_audit_case_count'] == 9
assert r['timing_samples'] == 0 and r['candidate_created'] is False
assert r['official_peak_fraction'] is None and r['memory_safety_executed'] is False
assert r['native_shapes_in_order'] == [4096, 4127, 1, 8192, 512, 1000]
assert r['native_seeds'] == [42, 123, 456]
assert [stage['exit_status'] for stage in r['stages']] == [0, 0]
native_log = (run / 'native-check-v2.log').read_text()
assert str(problem / 'check.py') in native_log.splitlines()[0]
assert native_log.splitlines()[-1] == 'PASS'
launcher = json.loads((run / 'gates-v2.log.launcher.json').read_text())
assert launcher['exit_code'] == 0
assert launcher['command'][-1].endswith('run_correctness_gates_v2.py')
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == r['device_uuid']
assert launcher['environment_overrides']['KBH_NUMERIC_STRESS'] == '1'
audit = json.loads((run / 'audit-v2/audit.json').read_text())
assert audit['passed'] and len(audit['results']) == r['independent_audit_case_count'] == 9
assert all(case['passed'] and case['finite'] for case in audit['results'])
assert [case['case'] for case in audit['results']] == [
    'covered_tail', 'single_token_single_expert', 'skew_all_routes_one_expert',
    'empty_expert_255', 'same_address_changed_values', 'new_address_same_values',
    'new_request_preserves_old_output', 'same_address_changed_weight', 'new_address_new_weight']
assert (run / 'audit-v2/audit.log').read_text().splitlines()[-1] == 'PASS: 9 route/state cases'
assert (run / 'native_problem/cuda_language.json').is_file()
assert json.loads((run / 'native_problem/cuda_language.json').read_text())['ok'] is True
qualified_source = {'source/' + name: (problem / name) for name in
                    ('solution.py', 'moe_fused_silu.cu', 'reference.py', 'check.py',
                     'benchmark.py', 'problem.yaml', 'shapes.py')}
qualified_source.update({'native_copy/' + name: run / 'native_problem' / name for name in
                         ('solution.py', 'moe_fused_silu.cu', 'reference.py', 'check.py',
                          'benchmark.py', 'problem.yaml', 'shapes.py')})
qualified_source['object'] = build / 'moe_fused_silu.cuda.o'
qualified_source['extension'] = build / 'glm52_moe_n64_prototype.so'
for key, path in qualified_source.items():
    if key.startswith('source/') or key.startswith('native_copy/'):
        assert r['source_sha256'][key.split('/', 1)[1]] == sha(path), key
    else:
        assert r[key + '_sha256'] == sha(path), key
v1 = json.loads((run / 'gate-result-v1.json').read_text())
assert v1['native_case_count'] == v1['independent_audit_case_count'] == 0
assert (project / 'observability/iterations/round-068-n64-local-numerical-admission-01.json').is_file()
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
manifest_path = run / 'evidence-manifest-v1.json'
iteration_path = run / 'dashboard-r069-v1.json'
manifest = run / 'evidence-manifest-v1.json'
observation = project / 'observability/iterations/round-069-n64-native54-and-nine-audits-01.json'
assert not manifest.exists() and not iteration_path.exists() and not observation.exists()
manifest = run / 'evidence-manifest-v1.json'
manifest_record = {
    'kind': 'r069_n64_native54_and_nine_audit_observed',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 69,
    'prior_r068_manifest_sha256': sha(prior / 'evidence-manifest-v1.json'),
    'device_uuid': r['device_uuid'], 'object_sha256': r['object_sha256'],
    'extension_sha256': r['extension_sha256'],
    'executed_gate_driver_v2_sha256': sha(run / 'run_correctness_gates_v2.py'),
    'executed_closure_script_sha256': sha(Path(__file__).resolve()),
    'entry_guard_official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'native_check_cases_passed': 54, 'native_shape_seed_stress_order': r['native_shapes_in_order'],
    'independent_audits_passed': 9, 'actual_n64_forwards_this_round': 63,
    'first_host_import_failure_forward_count': 0,
    'memory_safety_executed': False, 'memory_safety_admitted': False,
    'formal_timing_samples': 0, 'timing_admitted': False,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'knowledge_uses': [],
}
manifest_record['source_and_result_hashes'] = {
    key: {'path': str(path.relative_to(root)), 'sha256': sha(path)}
    for key, path in qualified_source.items()}
manifest_record['result_hashes'] = {name: sha(run / name) for name in [
    'gate-result-v2.json', 'native-check-v2.log',
    'frozen-sources-v2.json', 'official-dependencies-v2.json',
    'gates-v2.log', 'gates-v2.log.launcher.json', 'native_problem/cuda_language.json',
    'audit-v2/audit.json', 'audit-v2/audit.log']}
manifest_record['zero_forward_host_attempt_hashes'] = {
    name: sha(run / name) for name in ['gate-result-v1.json', 'native-check-v1.log',
                                       'gates-v1.log', 'gates-v1.log.launcher.json']}
manifest_path.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem, 'project': str(project.relative_to(root)),
    'round': 69, 'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N64未修改native54通过且九项route/state审计通过，仍未测试速度与memory-safety',
    'summary': '沿用hash核验的同一N64对象，不重复失败的N192。修正零forward的主机import路径后，未修改native checker在真实六个shape×三seed×三stress完成54个reference比较，含T=8192；独立audit_moe九项route/输入地址/输出独立/权值地址审计全部通过。本次只有correctness，不给speed/occupancy或cache结论。',
    'workload': '原始N64 solution/reference由固定问题路径导入，不变checker绝对路径执行、fresh clone cwd读取相同problem/source和写sidecar；实际顺序4096,4127,1,8192,512,1000，seed42/123/456，nominal/small_hidden/large_hidden。另一独立进程固定route/输入权重变异审计九例。GPU UUID固定GPU6 mask后ordinal0，BF16/FP32 accum、top-k8+shared、全K/I。无benchmark或CUDA timing。',
    'status': 'observed', 'comparison_key': None,
    'baseline_id': 'round-068-n64-local-numerical-admission-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'N64现在具备完整native correctness和独立状态证据；本round明确跳过memory-safety与timing，因此不是production promotion不是C011，也不创建trajectory点。后续只能另行办理N64自己的memory-safety及准入；不能用C010旧memcheck替代。',
    'limitations': '无N64 sanitizer/memcheck，未获准或实施timing，无matched clocks/ABBA/逐shape样本/官方peak_fraction。未证明N64快于C010，也不从token padding推导收益。保留v1 host import失败：它发生在任何CUDA forward之前，并非数值拒绝。CUDA静态资源不能换算动态占用率或stall。真实官方最好仍为0.0967，未严格超过0.1440或0.1500。knowledge_uses为空，无其他模型trace/未授权commit/push。',
    'stages': [{'name': 'first_clone_host_import_path_failure_zero_forward', 'status': 'failed'},
               {'name': 'corrected_host_path_with_identical_candidate_and_dependencies', 'status': 'completed'},
               {'name': 'native_full_six_shape_seed_stress_check_54', 'status': 'completed'},
               {'name': 'nine_independent_route_state_audits', 'status': 'completed'},
               {'name': 'n64_memory_safety', 'status': 'skipped'},
               {'name': 'timing_benchmark_candidate_and_trajectory', 'status': 'skipped'}],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest_path, run / 'diagnosis-before.md', run / 'diagnosis-after.md', run / 'host-preparation-v1.md',
        run / 'run_correctness_gates_v2.py', run / 'gate-result-v2.json',
        run / 'native-check-v2.log', run / 'gates-v2.log', run / 'gates-v2.log.launcher.json',
        run / 'frozen-sources-v2.json', run / 'official-dependencies-v2.json',
        run / 'native_problem/cuda_language.json', run / 'audit-v2/audit.json', run / 'audit-v2/audit.log',
        run / 'gate-result-v1.json', run / 'native-check-v1.log',
        prior / 'evidence-manifest-v1.json', prior / 'unit-result-v1.json',
        build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n64_prototype.so',
        project / 'observability/iterations/round-068-n64-local-numerical-admission-01.json',
    ]],
    'hypothesis': 'N64降低低route-count expert的token padding可能改善中小shape，但大expert可能增加reload；native54和九审计只排除数值/状态不成立，不能决定性能取舍。下一场是独立memory-safety gate；之后才可能有同频AB/BA逐shape实测。',
    'formal_correctness_records': 63, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest_path),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
after = run / 'diagnosis-after.md'
assert not after.exists()
after.write_text(f'''# R069 closeout: N64 passes native54 and nine route/state audits

## Actual result

- Unchanged native checker: **54 passed solution/reference comparisons**, covering the
  fixed shape order 4096, 4127, 1, 8192, 512, 1000, seeds 42/123/456 and the three
  official numeric-stress contexts, including full T=8192.
- Independent `audit_moe.py`: **9/9 passed**, with every returned output finite.
- Actual N64 forwards in this round: **63** (54 native + nine audit). No answer caching,
  reduced K/top-k/shared work, modified tolerance or official/evaluator source changes.
- No CUDA-event measurements, benchmark samples, official score, candidate creation or
  new trajectory point. N64 memory-safety/sanitizer was **not** run in this round.

## Five-direction assessment

Compute: the complete BF16 input/output and FP32-accumulation computation is now validated
on the full official shape/set-of-seeds/stresses, plus the independent route/state cases.
Memory/layout: cache invalidation and fresh output checks pass; no measured bandwidth or
cache counters were obtained. Scheduling: N64 remains the two-declaration TB_N change from
C010, with no claimed occupancy or latency benefit. Overlap: no new streams or overlap added.
Communication: no device-to-device communication; no new host-synchronization assumption.

The retained v1 run is a pre-CUDA `src` import-path failure, with zero forward, not a
numerical rejection of N64. The v2 driver preserves its clone and invokes the original
check by absolute native path, keeping exact original source/SO cache binding. Both parent
launcher and child stage exits are explicit successes in the resulting record, not process-
activity guesses. The saved object remains {r['object_sha256']},
and the SO remains {r['extension_sha256']}.

## Admission boundary and next falsification

Correctness and state are observed; production/performance are **not** confirmed. This does
not admit timing, produce C011, or use C010's memcheck as N64 evidence. A separate N64
memory-safety gate remains necessary before any matched-clock timing admission. The
unresolved tradeoff is padding reduction versus larger-expert tile/reload count, which only
proper per-shape timing can decide. Official best remains **0.0967**, not above the strict
0.1440 or strong 0.1500 targets. `knowledge_uses=[]`; no other model/website optimization
trace, evaluator modification, commit or push.
''')
validate_record(record, 'iteration', root)
iteration_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 69, 'native54_passed': True, 'independent_audit_cases_passed': 9,
                  'memory_safety_executed': False, 'timing_samples': 0, 'candidate_created': False,
                  'manifest_sha256': sha(manifest_path), 'dashboard_input_sha256': sha(iteration_path),
                  'schema_validation': 'passed'}, indent=2))

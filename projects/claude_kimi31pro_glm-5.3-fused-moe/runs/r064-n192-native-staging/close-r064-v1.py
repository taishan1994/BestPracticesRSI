"""Seal R064, including host faults and detachment of saved staging buffers."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r064-n192-native-staging'
build = project / 'runs/r061-n192-static-resource-audit/build-n192-sm120-v1'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
r = json.loads((run / 'diagnostic-result-v2.json').read_text())
launcher = json.loads((run / 'native-v1.log.launcher.json').read_text())
previous_run = project / 'runs/r062-n192-failure-memory-staging'
previous_manifest = json.loads((previous_run / 'evidence-manifest-v1.json').read_text())
trajectory_sha = previous_manifest['official_trajectory_sha256']
assert sha(project / 'observability/trajectory.json') == trajectory_sha
assert r['original_driver_exit_code'] == launcher['exit_code'] == 1
assert json.loads((run / 'cpu-recovery-boundary-fix.log.launcher.json').read_text())['exit_code'] == 0
assert r['original_forward_after_sync_marker_count'] == 1
assert r['actual_n192_forward_count'] == 1
assert r['additional_solution_forward_count'] == r['additional_reference_forward_count'] == 0
assert not r['cuda_initialized_during_recovery'] and not r['compute_sanitizer_executed']
assert not r['official_check_correctness_pass'] and r['official_check_message'] == 'solution contains NaN'
assert r['reference_output_all_finite'] and not r['xg_matches_nine_true_rows']
assert r['stages']['output']['finite'] == 1344 and r['stages']['output']['nan'] == 2752
assert sha(run / 'native_stage_driver_v1.py') == r['original_driver_sha256']
assert sha(run / 'recover_result_cpu_only_v1.py') == r['cpu_recovery_sha256']
assert sha(run / 'diagnosis-before.md') == r['diagnosis_before_sha256']
assert not r['standalone_workspace_passed_to_n192_forward']
assert not r['saved_stage_bytes_bound_to_actual_n192_workspace']

# Statically establish why the standalone stage buffer was not the forward's workspace.
source = (run / 'native_stage_driver_v1.py').read_text()
assert 'workspace = torch.full((solution._ext.workspace_bytes(1),)' in source
assert 'actual_out = sol(*inputs)' in source and 'sol._workspaces[' not in source
wrapper_path = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype/solution.py'
wrapper = wrapper_path.read_text()
assert 'workspace = self._workspaces.get(key)' in wrapper
assert 'self._workspaces[key] = workspace' in wrapper
for name, expected in r['source_sha256'].items():
    assert sha(wrapper_path.parent / name) == expected
assert sha(build / 'moe_fused_silu.cuda.o') == r['object_sha256']
assert sha(build / 'glm52_moe_n192_prototype.so') == r['extension_sha256']
for name, stage in r['stages'].items():
    path = run / f'{name}-bf16-bits-v1.bin'
    assert path.stat().st_size == 2 * stage['elements']
    assert sha(path) == stage['raw_sha256']
    assert stage['bitwise_equal_to_r062']
    assert path.read_bytes() == (previous_run / path.name).read_bytes()
assert (run / 'reference-output-bf16-bits-v1.bin').read_bytes() == (previous_run / 'reference-output-bf16-bits-v1.bin').read_bytes()
assert r['timing_samples'] == 0 and not r['candidate_created']
assert r['official_peak_fraction'] is None

manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r064-v1.json'
observation = project / 'observability/iterations/round-064-n192-native-unbound-workspace-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
excluded = {manifest.name, iteration.name, 'close-r064-v1.log', 'close-r064-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    relative = str(path.relative_to(run))
    if path.is_file() and relative not in excluded and '__pycache__' not in relative:
        files[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r064_native_forward_with_post_forward_host_fault_and_unbound_stage_workspace',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 64, 'files': files,
    'original_driver_exit_code': 1, 'cpu_recovery_exit_code': 0,
    'additional_gpu_forward_for_recovery': 0, 'actual_n192_forward_count': 1,
    'standalone_stage_workspace_passed_to_forward': False,
    'stage_bitwise_equal_to_r062': True,
    'reference_matched_diagnostic_count': 0, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'root_cause_confirmed': False, 'official_trajectory_sha256': trajectory_sha,
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem,
    'project': str(project.relative_to(root)), 'round': 64,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N192无插桩输出仍失败，并发现此前staging workspace未真正传入',
    'summary': '冻结N192无插桩单次前向完成同步后即遇到主机reshape序列化错误；未重复前向，CPU读取已保存输出后官方checker为solution contains NaN（2752/4096）。进一步发现R062/R064的独立poison workspace未传给Model内部实际前向，其全FF三阶段不能诊断真实kernel；这些字节与R062相同。下一轮必须直接传入真实workspace，禁止计时。',
    'workload': '同一冻结N192 SO，指定GPU UUID，T=1/seed42八真实路由和shared、BF16/FP32 accum，GPU权重seed2026；一次无插桩forward和完整reference，零计时。',
    'status': 'failed', 'comparison_key': None,
    'baseline_id': 'round-062-n192-memcheck-warning-poisoned-stages-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'stages': [
        {'name': 'preregistered_native_control', 'status': 'completed'},
        {'name': 'one_real_uninstrumented_forward_and_sync', 'status': 'completed'},
        {'name': 'original_driver_post_forward_serialization', 'status': 'cancelled'},
        {'name': 'cpu_recovery_and_workspace_ownership_correction', 'status': 'completed'},
        {'name': 'unchanged_nominal_checker_on_saved_outputs', 'status': 'completed'},
        {'name': 'n192_candidate_admission_timing_and_official_score', 'status': 'skipped'},
    ],
    'decision': 'H37不能将全poison归因为instrumentation或某个N192 kernel：那些stage buffer未传入真实forward。当前输出无插桩仍NaN，R061原始失败未复现/未排除，N192保持淘汰。只开一个直接workspace binding的独立诊断，不运行旧H34。',
    'limitations': '只有新GPU权重T=1一次真实输出，不是R061原权重或native54/官评。原驱动exit1为forward后序列化错误；CPU恢复零CUDA、拾取保存bits，不是更干净重跑。没有实际N192中间stage、memory-safety、timing、制造C011、promotion证据；不使用其他模型trace。',
    'hypothesis': 'H37真实结果：N192无插桩输出NaN；但所有以未绑定poison workspace为依据的GEMM/gather解释均撤销，只对实际caller-owned workspace进行下一次有界检查。',
    'evidence': [str(path.relative_to(root)) for path in [
        manifest, run / 'diagnosis-before.md', run / 'cpu-recovery-v2.log', run / 'diagnosis-after.md',
        run / 'interruption-v1.md', run / 'native_stage_driver_v1.py',
        run / 'recover_result_cpu_only_v1.py', run / 'native-v1.log',
        run / 'native-v1.log.launcher.json', run / 'diagnostic-result-v1.json',
        run / 'diagnostic-result-v2.json', run / 'gathered_x-bf16-bits-v1.bin',
        run / 'w1_hidden-bf16-bits-v1.bin', run / 'w2_down-bf16-bits-v1.bin',
        run / 'output-bf16-bits-v1.bin', run / 'reference-output-bf16-bits-v1.bin',
        build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n192_prototype.so',
    ]],
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'actual_n192_forward_count': 1, 'additional_recovery_forward_count': 0,
    'stage_workspace_passed_to_forward': False, 'post_forward_host_fault': True,
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': trajectory_sha,
    'evidence_manifest_sha256': sha(manifest),
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 64, 'actual_n192_forward_count': 1,
                  'official_check_correctness_pass': False,
                  'saved_stage_workspace_was_used_by_forward': False,
                  'formal_timing_samples': 0, 'candidate_created': False,
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration)}, indent=2))

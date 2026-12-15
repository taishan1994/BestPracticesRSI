"""Seal the R065 direct-forward observation lost to a host ordering fault."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

run = Path(__file__).resolve().parent
project = run.parents[1]
root = run.parents[3]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
log = (run / 'direct-v1.log').read_text()
launcher = json.loads((run / 'direct-v1.log.launcher.json').read_text())
assert launcher['exit_code'] == 1
assert log.count('AFTER_REAL_FORWARD') == 1 and 'NameError' in log
assert log.index('AFTER_REAL_FORWARD') < log.index('NameError')
assert not list(run.glob('*-bf16-bits-v1.bin'))
assert not (run / 'diagnostic-result-v1.json').exists()
assert not (run / 'route-metadata-v1.json').exists()
source = (run / 'direct_workspace_driver_v1.py').read_text()
assert 'actual_out = solution._ext.forward(*inputs, *packed, workspace)' in source
assert 'cursor = xg_bytes + hidden_bytes + down_bytes' in source
trajectory_sha = sha(project / 'observability/trajectory.json')
manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r065-v1.json'
observation = project / 'observability/iterations/round-065-n192-host-ordering-lost-observation-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
files = {}
for path in sorted(run.iterdir()):
    if path.is_file() and path.name not in {manifest.name, iteration.name, 'close-r065-v1.log', 'close-r065-v1.log.launcher.json'}:
        files[path.name] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r065_direct_forward_completed_but_no_saved_numeric_observation',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 65, 'files': files,
    'actual_direct_n192_forward_count': 1, 'saved_stage_files': 0,
    'numeric_observation_recovered': False, 'post_forward_host_ordering_fault': True,
    'workspace_explicitly_passed': True, 'timing_samples': 0,
    'formal_correctness_records': 0, 'candidate_created': False,
    'official_peak_fraction': None, 'official_trajectory_sha256': trajectory_sha,
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem, 'project': str(project.relative_to(root)),
    'round': 65, 'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N192显式workspace前向完成，但主机顺序错误使观察丢失',
    'summary': '冻结N192扩展收到了显式workspace并同步完成，但新增metadata块错误地先于xg_bytes定义而NameError。错误发生在任何stage保存、reference checker或结果序列化前，故本轮回没有数值结论。零计时、零提分。',
    'workload': '保留N192 SO、T=1/seed42、GPU权重seed2026、BF16、完整九份专家计算，无插桩，一次direct forward。保留原始主机错误。',
    'status': 'failed', 'comparison_key': None,
    'baseline_id': 'round-064-n192-native-unbound-workspace-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'H38因观察器顺序错误不能判断真实workspace；只允许另开简化直接SO诊断，不能把无效轮次算作候选通过或计时复测。',
    'limitations': '前向确实同步完成，但输出和真实阶段bits未保存；native54、cache wrapper、numeric stress、memcheck、timing、official score、C011均未执行/未获准入。',
    'stages': [
        {'name': 'frozen_object_and_direct_workspace_forward', 'status': 'completed'},
        {'name': 'metadata_and_stage_capture', 'status': 'cancelled'},
        {'name': 'unchanged_numeric_checker', 'status': 'skipped'},
        {'name': 'timing_and_official_score', 'status': 'skipped'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [manifest, run / 'diagnosis-before.md',
        run / 'diagnosis-after.md', run / 'direct_workspace_driver_v1.py', run / 'direct-v1.log',
        run / 'direct-v1.log.launcher.json']],
    'hypothesis': 'H38未形成数值观察；主机错误不用于推断N192 kernel数值或内存结论。',
    'actual_direct_n192_forward_count': 1, 'saved_stage_files': 0,
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': trajectory_sha, 'evidence_manifest_sha256': sha(manifest),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 65, 'numeric_observation_recovered': False,
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration)}, indent=2))

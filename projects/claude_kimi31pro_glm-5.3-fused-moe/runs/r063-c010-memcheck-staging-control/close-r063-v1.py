"""Seal the R063 interrupted v1 and actual passing C010 v2 control."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r063-c010-memcheck-staging-control'
build = project / 'runs/r027-c010-device-groups-lda/build-local'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((run / 'diagnostic-result-v2.json').read_text())
launcher = json.loads((run / 'memcheck-v2.log.launcher.json').read_text())
raw = (run / 'memcheck-v2.log').read_text()
assert launcher['exit_code'] == 0 and '========= ERROR SUMMARY: 0 errors' in raw
assert 'Selective device code recompilation' not in raw
assert 'Invalid __global__' not in raw and 'Invalid read' not in raw and 'Invalid write' not in raw
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert r['actual_c010_forward_count'] == 1 and r['actual_n192_forward_count'] == 0
assert r['reference_output_all_finite'] and r['official_check_correctness_pass']
assert r['official_check_message'] == 'ok (atol=0.08, rtol=0.08)'
assert r['xg_matches_nine_true_rows'] is True and r['xg_all_poison_ffff'] is False
for name, s in r['stages'].items():
    assert s['all_finite'] and s['nan'] == s['inf'] == 0 and s['finite'] == s['elements']
    path = run / f'{name}-bf16-bits-v2.bin'
    assert path.stat().st_size == 2 * s['elements']
assert (run / 'reference-output-bf16-bits-v2.bin').stat().st_size == 8192
assert r['driver_sha256'] == sha(run / 'memcheck_stage_control_v2.py')
assert r['weight_initialization']['initial_cuda_rng_state_sha256'] == json.loads((project / 'runs/r062-n192-failure-memory-staging/diagnostic-result-v1.json').read_text())['new_weight_initialization']['initial_cuda_rng_state_sha256']
assert r['input'] == json.loads((project / 'runs/r062-n192-failure-memory-staging/diagnostic-result-v1.json').read_text())['input']
assert sha(build / 'moe_fused_silu.cuda.o') == r['object_sha256']
assert sha(build / 'glm52_moe_c010_device_groups_lda.so') == r['extension_sha256']
assert (build / 'lock').stat().st_size == 0  # The historical file was deliberately not removed.
assert not (run / 'diagnostic-result-v1.json').exists()
assert r['timing_samples'] == 0 and r['official_peak_fraction'] is None
assert r['python_cache_wrapper_tested'] is False
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'

manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r063-v1.json'
observation = project / 'observability/iterations/round-063-c010-memcheck-stage-control-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
excluded = {manifest.name, iteration.name, 'close-r063-v1.log', 'close-r063-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    rel = str(path.relative_to(run))
    if path.is_file() and rel not in excluded and '__pycache__' not in rel:
        files[rel] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r063_c010_stage_control_with_preserved_host_lock_interruption',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 63, 'files': files,
    'v1_pre_forward_interrupted': True, 'v1_admitted_forward_count': 0,
    'v2_actual_c010_forward_count': 1, 'actual_n192_forward_count': 0,
    'reference_matched_control_count': 1, 'xg_true_rows': 9,
    'clean_sanitizer_for_this_v2_control_only': True,
    'formal_timing_samples': 0, 'new_official_correctness_count': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem,
    'project': str(project.relative_to(root)), 'round': 63,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'C010同条件memcheck/staging控制通过，N192正常执行对照待独立诊断',
    'summary': '用与R062相同的输入、GPU权重、poison和官方checker直接调用冻结C010 N128 SO，完成一次真实前向，9个真实gather行逐位匹配输入，gather/W1/W2/output全finite，nominal checker通过，memcheck原始ERROR SUMMARY为0。首次JIT load因历史空lock在forward前停顿，v1进程树停止且原始日志保留，v2改为无编译的直接SO加载；本控制不验证Python缓存wrapper，不涉及N192重跑或计时。',
    'workload': '指定GPU UUID、SM120，T=1/seed42真实官方输入、八routed+一shared、完整H/I；GPU权重seed2026和RNG状态与R062相同，工作区0xFF poison，真实权重pack、C010扩展forward和完整reference。保存四阶段BF16 bits。',
    'status': 'observed', 'comparison_key': None,
    'baseline_id': 'round-062-n192-memcheck-warning-poisoned-stages-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'H36证明此staging/memcheck流程能实际运行C010并取得真实全finite、reference-matched输出，不是通用工具故障。它未定位N192具体根因，未复活N192；仅允许独立预登记的无插桩N192固定diagnostic对照，不恢复任何计时。',
    'limitations': 'v2调用retained SO的pack/forward，不是C010 Python Model/cache门禁，不是重新官方correctness或官评。只有T=1一组新GPU权重和一个控制forward。v1为宿主锁等待、未有forward marker，已中断且无process exit可填，未删除lock。没有原生N192重复、bounds/stress/native54/nine audits/timing/score/C011，没有DRAM/occupancy推断。无其他模型trace，不commit/push。',
    'stages': [
        {'name': 'v1_jit_load_preexisting_lock_pre_forward_interruption', 'status': 'stopped'},
        {'name': 'v2_hash_verified_direct_c010_so_import', 'status': 'completed'},
        {'name': 'one_real_c010_forward_and_full_reference', 'status': 'completed'},
        {'name': 'true_xg_and_stage_bits_saved', 'status': 'completed'},
        {'name': 'unchanged_nominal_checker', 'status': 'passed'},
        {'name': 'application_memcheck', 'status': 'passed_zero_errors'},
        {'name': 'n192_normal_control_native54_timing_and_official_score', 'status': 'not_run'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md',
        run / 'interruption-v1.md', run / 'preflight-lock-v1.json',
        run / 'memcheck_stage_control_v1.py', run / 'memcheck-v1.log',
        run / 'memcheck-v1.log.launcher.json', run / 'memcheck_stage_control_v2.py',
        run / 'memcheck-v2.log', run / 'memcheck-v2.log.launcher.json',
        run / 'diagnostic-result-v2.json', run / 'gathered_x-bf16-bits-v2.bin',
        run / 'w1_hidden-bf16-bits-v2.bin', run / 'w2_down-bf16-bits-v2.bin',
        run / 'output-bf16-bits-v2.bin', run / 'reference-output-bf16-bits-v2.bin',
        build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_c010_device_groups_lda.so',
    ]],
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': 'H36：同一staging/memcheck条件下C010是可用控制还是同样异常？实际结果：C010普通扩展前向真实写入全部stage，匹配官方reference，sanitizer零error；R062异常不能归为通用stage/finite工具故障。',
    'actual_c010_forward_count': 1, 'actual_n192_forward_count': 0,
    'formal_correctness_records': 0, 'reference_matched_control_count': 1,
    'formal_timing_samples': 0, 'v1_pre_forward_interrupted': True,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 63, 'actual_c010_forwards': 1, 'official_check_pass': True,
                  'memcheck_errors': 0, 'xg_true_rows': 9, 'v1_stopped_pre_forward': True,
                  'formal_timing_samples': 0, 'candidate_created': False,
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration)}, indent=2))

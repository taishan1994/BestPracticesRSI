"""Close R066 without changing retained raw observations or official trajectory."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r066-n192-direct-so-stage-capture'
build = project / 'runs/r061-n192-static-resource-audit/build-n192-sm120-v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((run / 'diagnostic-result-v1.json').read_text())
comparison = json.loads((run / 'stage-comparison-cpu-v1.json').read_text())
refined = json.loads((run / 'stage-comparison-cpu-v2.json').read_text())
launcher = json.loads((run / 'direct-v1.log.launcher.json').read_text())
log = (run / 'direct-v1.log').read_text()
assert launcher['exit_code'] == 0
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert 'AFTER_REAL_FORWARD: one direct frozen-object forward completed and synced' in log
assert r['actual_n192_forward_count'] == 1 and r['timing_samples'] == 0
assert r['workspace_directly_passed_to_extension'] is True
assert r['official_check_correctness_pass'] is False
assert r['official_check_message'] == 'solution contains NaN'
assert r['stages']['gathered_x']['finite'] == 36864
assert r['stages']['gathered_x']['poison_ffff_count'] == 0
assert all(r['xg_row_matches']) and r['reference_output_all_finite']
assert r['stages']['w1_hidden']['finite'] == 18314
assert r['stages']['w1_hidden']['nan'] == 58 and r['stages']['w1_hidden']['inf'] == 60
assert r['stages']['w2_down']['finite'] == 0 and r['stages']['w2_down']['nan'] == 36864
assert r['stages']['output']['finite'] == 0 and r['stages']['output']['nan'] == 4096
assert r['driver_sha256'] == sha(run / 'direct_so_stage_capture_v1.py')
assert sha(build / 'moe_fused_silu.cuda.o') == r['object_sha256']
assert sha(build / 'glm52_moe_n192_prototype.so') == r['extension_sha256']
for name, digest in r['source_sha256'].items():
    assert sha(project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype' / name) == digest
for name, stage in r['stages'].items():
    filename = 'reference-output-bf16-bits-v1.bin' if name == 'reference_output' else f'{name}-bf16-bits-v1.bin'
    path = run / filename
    assert path.stat().st_size == stage['elements'] * 2
    assert sha(path) == stage['raw_sha256']
assert comparison['cuda_initialized_during_cpu_analysis'] is False
assert comparison['additional_gpu_forward_count'] == 0
assert refined['cuda_initialized_during_cpu_analysis'] is False
assert refined['additional_gpu_forward_count'] == 0
assert refined['prior_analysis_sha256'] == sha(run / 'stage-comparison-cpu-v1.json')
assert refined['source_w1_sha256'] == sha(run / 'w1_hidden-bf16-bits-v1.bin')
assert refined['finite_abs_gt_1e30'] == 247 and refined['finite_elements'] == 18314
assert refined['finite_abs_lte_12_5'] == 16310
assert refined['root_cause_proven'] is False
assert refined['timing_samples'] == 0 and r['candidate_created'] is False
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'

manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r066-v1.json'
observation = project / 'observability/iterations/round-066-n192-direct-workspace-stage-bits-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
excluded = {manifest.name, iteration.name, 'close-r066-v1.log', 'close-r066-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    rel = str(path.relative_to(run))
    if path.is_file() and rel not in excluded and '__pycache__' not in rel:
        files[rel] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r066_direct_bound_workspace_stage_capture_numerical_failure',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 66, 'files': files,
    'actual_n192_forward_count': 1, 'cpu_recovery_or_comparison_forward_count': 0,
    'actual_workspace_directly_bound': True, 'true_xg_rows': 9,
    'w1_finite': 18314, 'w1_nan': 58, 'w1_inf': 60,
    'w2_finite': 0, 'output_finite': 0,
    'nominal_unchanged_checker_pass': False,
    'cpu_analysis_v2_finite_abs_gt_1e30': 247,
    'root_cause_proven': False, 'formal_timing_samples': 0,
    'formal_correctness_records': 0, 'candidate_created': False,
    'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'retained_source_and_binary_unchanged': True,
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem,
    'project': str(project.relative_to(root)), 'round': 66,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N192真实工作区完整落盘：gather正确但首段GEMM后已出现非有限值',
    'summary': '直接加载哈希核验的冻结N192 SO，显式传入poison workspace并同步后先保存真实stage bits，彻底排除R062/R064独立workspace未绑定的观察混淆。T=1真实九行XG逐位正确，W1有58 NaN/60 Inf，W2和output全NaN，官方nominal checker失败；CPU FP64比较另见247个>|1e30|的有限W1值，但不把C010当作bit-exact一级oracle。',
    'workload': '固定GPU UUID/SM120；GPU权重seed2026，T=1/seed42真实输入；八不同routed experts和shared，完整BF16 K/top-k/FP32 accum。一次hash核验的直接SO forward，保存caller-owned workspace XG/W1/W2、output/reference及metadata。后续两轮CPU-only分析零CUDA forward。禁止timing。',
    'status': 'failed', 'comparison_key': None,
    'baseline_id': 'round-063-c010-memcheck-stage-control-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'H39证实在真正绑定工作区下gather/route正确，异常已在W1阶段出现，W2与输出受其污染；不能推断具体tile、predicate、fragment或compiler根因。N192仍拒绝，不因launcher exit0或stage命中而提分；任何修复须新源码/对象并重新数值准入，禁止复活旧H34计时。',
    'limitations': '只有一个新GPU权重的T=1观察，不能代表R061原CPU RNG样本，未执行native54、全numeric stress、Python cache wrapper、九审计、修复 candidate memcheck或timing。具体N192 W1大范围稀疏异常机理未证明；无invalid-access或硬件counter结论。CPU比较v1部分FP32均值溢出，由独立v2 FP64纠正，原始v1保留。没有official score、C011、其他模型trace、commit/push。',
    'stages': [
        {'name': 'frozen_object_and_source_identity', 'status': 'completed'},
        {'name': 'one_true_direct_forward_with_bound_workspace', 'status': 'completed'},
        {'name': 'stage_bits_saved_before_optional_host_processing', 'status': 'completed'},
        {'name': 'routing_gather_and_nonfinite_observation', 'status': 'completed'},
        {'name': 'unchanged_nominal_checker', 'status': 'failed'},
        {'name': 'cpu_only_stage_comparison_fp64_refinement', 'status': 'completed'},
        {'name': 'candidate_admission_timing_and_official_score', 'status': 'skipped'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md',
        run / 'direct_so_stage_capture_v1.py', run / 'direct-v1.log',
        run / 'direct-v1.log.launcher.json', run / 'diagnostic-result-v1.json',
        run / 'route-metadata-v1.json', run / 'gathered_x-bf16-bits-v1.bin',
        run / 'w1_hidden-bf16-bits-v1.bin', run / 'w2_down-bf16-bits-v1.bin',
        run / 'output-bf16-bits-v1.bin', run / 'reference-output-bf16-bits-v1.bin',
        run / 'analyze_stages_cpu_v1.py', run / 'stage-comparison-cpu-v1.json',
        run / 'refine_stage_comparison_cpu_v2.py', run / 'cpu-refinement-v2.log',
        run / 'stage-comparison-cpu-v2.json',
        build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n192_prototype.so',
    ]],
    'hypothesis': 'H39实际结果：caller-owned N192工作区首段hidden已含NaN/Inf及少量极端有限值，而非此前错误观察的九行全poison gather。根因仍开放，未用CUTLASS静态阅读替代动态证明。',
    'actual_n192_forward_count': 1, 'cpu_analysis_forward_count': 0,
    'stage_workspace_passed_to_forward': True, 'saved_stage_files': 5,
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 66, 'actual_n192_forwards': 1,
                  'w1_nan': 58, 'w1_inf': 60, 'checker_pass': False,
                  'formal_timing_samples': 0, 'candidate_created': False,
                  'manifest_sha256': sha(manifest),
                  'dashboard_input_sha256': sha(iteration)}, indent=2))

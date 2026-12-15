"""Seal R061's real numeric rejection and its explicit Dashboard input."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r061-n192-static-resource-audit'
manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r061-v1.json'
record_id = 'round-061-n192-static-pass-numeric-fail-01'
observation = project / f'observability/iterations/{record_id}.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
static = json.loads((run / 'resource-audit-v1.json').read_text())
unit = json.loads((run / 'unit-result-v1.json').read_text())
build = json.loads((run / 'build-result-v1.json').read_text())
assert static['r061_static_resource_gate'] is True
assert static['shared_storage_types']['192']['pair_shared'] == 81936
assert static['shared_storage_types']['192']['ordinary_shared'] == 81936
assert static['device_attributes']['shared_mem_per_block_optin'] == 101376
assert static['forward_count'] == 0 and not static['r060_h32_admitted']
assert len(static['n192_kernels']) == 2
for item in static['n192_kernels']:
    assert item['registers'] == 244 and item['stack'] == item['local_bytes'] == 0
    assert not item['has_stack_local_ldst']
    assert item['hmma_kinds'] == {'16816.F32.BF16': 64}
assert build['compile_attempt_count'] == 1 and build['forward_count'] == 0
assert build['object_sha256'] == unit['static_source_object_sha256'] == static['object_sha256']
assert unit['extension_sha256'] == build['extension_sha256'] == static['extension_sha256']
assert sha(run / 'build-n192-sm120-v1/moe_fused_silu.cuda.o') == static['object_sha256']
assert sha(run / 'build-n192-sm120-v1/glm52_moe_n192_prototype.so') == static['extension_sha256']
assert unit['driver_sha256'] == sha(run / 'unit_n192_v1.py')
assert unit['status'] == 'failed' and unit['forward_count'] == 1
assert unit['reference_matched_pass_count'] == 0 and unit['records'] == []
assert unit['timing_samples'] == 0 and unit['official_peak_fraction'] is None
log = (run / 'unit-n192-v1.log').read_text()
assert 'assert torch.isfinite(sol_out).all().item()' in log
assert 'AssertionError' in log and 'SUMMARY failed 0 0' in log
assert (run / 'unit-n192-v1.log.launcher.json').is_file()
assert 'case.name for case in cases' in (run / 'unit_n192_v1.py').read_text()
assert not (run / 'paired-timing-result-v1.json').exists()
assert not (run / 'paired-timing-v1.log').exists()
for name in ['type-layout-v1.log', 'type-layout-v2.log', 'type-layout-v3.log',
             'type-layout-v4.log', 'type-layout-v5.log', 'type-layout-v5.log.launcher.json',
             'diagnosis-before.md', 'diagnosis-after.md', 'n192-resource-sm120-v1.log',
             'n192-sass-sm120-v1.log', 'resource-audit-v1.json', 'resource-audit-v1.log',
             'unit_n192_v1.py', 'unit-n192-v1.log', 'unit-result-v1.json',
             'timing-gate-preregistration-v1.md', 'paired_timing_n192_v1.py']:
    assert (run / name).is_file(), name
excluded = {manifest.name, iteration.name, 'close-r061-v1.log', 'close-r061-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    relative = str(path.relative_to(run))
    if not path.is_file() or relative in excluded or '__pycache__' in relative:
        continue
    files[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r061_static_pass_first_real_numeric_failure',
    'round': 61, 'created_utc': datetime.now(timezone.utc).isoformat(),
    'scope': 'Every file present at close except manifest/dashboard input, their later launch log and Python caches.',
    'files': files,
    'compile_attempts_for_frozen_n192_object': 1,
    'actual_n192_forward_count': 1,
    'failed_case': {'T': 1, 'seed': 42, 'stress': 'nominal', 'finite_output': False,
                    'predicate_checked_before_check_correctness': True},
    'reference_matched_pass_count': 0, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'paired_timing_started': False,
    'h33_static_resource_gate_passed': True,
    'h33_numeric_gate_passed': False,
    'r060_h32_admitted': False,
    'h34_started': False,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793',
    'root_cause_confirmed': False,
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1,
    'id': record_id,
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE',
    'round': 61,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N192静态资源通过但首个真实数值case失败，淘汰该版本',
    'summary': '独立SM120编译一次，W1/W2两枚grouped GEMM均244寄存器、stack/local零、无LDL/STL，各64条HMMA.16816.F32.BF16。N192 ordinary/pair SharedStorage均为81936 B，低于指定UUID设备的101376 B opt-in上限。随后真实T=1、seed42、nominal前向返回的输出未通过全finite断言，按预登记停止和淘汰，没有把host覆盖、静态资源或编译当数值/性能通过。',
    'workload': '固定GPU UUID和SM120、E256/top-k8/shared1/H4096/I2048、BF16输入权重输出、FP32 accumulation及完整K、C010 pair归约的BF16中间舍入及FP32 SiLU乘up未改。真实N192解决方案forward=1，reference-matched pass=0；初始finite断言在官方check_correctness前失败，故不把case冒充54 correctness。后续边界、三stress、路由/缓存失效检查均未执行；没有计时、official score、native54、memcheck或9 audits。条件H34计时脚本仅做准备，未启动。',
    'status': 'failed',
    'comparison_key': None,
    'baseline_id': 'round-060-c010-dram-counter-permission-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'N192静态配置可行，但真实输出非全finite，拒绝该冻结版本晋升且不再对其计时。原因未证实，不把失败归因于某个epilogue predicate或调度假设。后续任何研究必须新登记并保留独立对象/日志，不能以较小寄存器值、共享类型尺寸或host枚举推断性能。官方轨迹仍只有C001/C004/C008/C010，最佳C010=0.0967，没有C011。',
    'limitations': '真实失败只表明首个测试中至少N192输出未满足全finite，不表示每个元素都NaN/Inf，也不能证明W1/W2具体哪个阶段出错。没有重新跑失败样本来挑选窗口，没有检查所有后续case，没有memcheck结论，没有计时样本或A/B ratio。0.84065秒只记录driver部分host elapsed，不是kernel latency。R060的H32 DRAM假设仍未测定，无DRAM/stall/active occupancy实测。四次host探针失败均保留；v5仅测类型与设备属性，不是GPU输出验证。条件H34门槛未执行。无其他模型/网站trace，不commit/push。',
    'stages': [
        {'name': 'independent_frozen_n192_sm120_build', 'status': 'completed'},
        {'name': 'exact_shared_type_and_uuid_device_attribute_probe', 'status': 'completed'},
        {'name': 'sass_register_spill_and_hmma_static_audit', 'status': 'completed'},
        {'name': 'real_first_T1_nominal_numeric_case', 'status': 'failed'},
        {'name': 'remaining_reference_boundaries_stress_and_cache_gates', 'status': 'skipped'},
        {'name': 'conditional_H34_six_shape_paired_timing', 'status': 'skipped'},
        {'name': 'production_native54_memcheck_audits_and_official_score', 'status': 'skipped'},
    ],
    'evidence': [str(path.relative_to(root)) for path in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md',
        run / 'build-result-v1.json', run / 'build-n192-v1.log',
        run / 'build_n192_v1.py', run / 'resource-audit-v1.json',
        run / 'resource-audit-v1.log', run / 'n192-resource-sm120-v1.log',
        run / 'n192-sass-sm120-v1.log', run / 'type-layout-v5.log',
        run / 'type-layout-v5.log.launcher.json', run / 'type-layout-v4.log',
        run / 'type-layout-v3.log', run / 'type-layout-v2.log', run / 'type-layout-v1.log',
        run / 'unit_n192_v1.py', run / 'unit-n192-v1.log', run / 'unit-result-v1.json',
        run / 'unit-n192-v1.log.launcher.json',
        run / 'timing-gate-preregistration-v1.md', run / 'paired_timing_n192_v1.py',
    ]] + [str(path.relative_to(root)) for path in [
        project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype/moe_fused_silu.cu',
        project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype/solution.py',
        run / 'build-n192-sm120-v1/moe_fused_silu.cuda.o',
        run / 'build-n192-sm120-v1/glm52_moe_n192_prototype.so',
    ]],
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': 'H33静态门槛是否允许N192进入真实数值检查，与R060不可测的H32 DRAM假设分开。实际答案是静态通过、首个真实输出失败，不能晋升。',
    'formal_correctness_records': 0,
    'formal_timing_samples': 0,
    'actual_n192_forward_count': 1,
    'reference_matched_pass_count': 0,
    'failed_case': {'T': 1, 'seed': 42, 'stress': 'nominal', 'output_all_finite': False},
    'compiled_n192_object_count': 1,
    'n192_pair_shared_bytes': 81936,
    'max_shared_bytes_optin_under_required_uuid': 101376,
    'profiled_gpu_counter_launches': 0,
    'candidate_created': False,
    'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 61, 'status': 'failed', 'files': len(files),
                  'actual_n192_forwards': 1, 'formal_timing_samples': 0,
                  'candidate_created': False, 'official_peak_fraction': None,
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration)}, indent=2))

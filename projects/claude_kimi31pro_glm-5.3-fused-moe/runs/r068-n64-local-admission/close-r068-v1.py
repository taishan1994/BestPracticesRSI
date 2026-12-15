"""Seal the saved N64 local admission; no GPU work, timing or official benchmark."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import difflib
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r068-n64-local-admission'
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
parent = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
build = run / 'build-n64-sm120-v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((run / 'unit-result-v1.json').read_text())
b = json.loads((run / 'build-result-v1.json').read_text())
launcher = json.loads((run / 'unit-n64-v2.log.launcher.json').read_text())
assert r['status'] == 'passed' and r['forward_count'] == 131
assert r['reference_matched_pass_count'] == len(r['records']) == 130
assert r['timing_samples'] == 0 and r['candidate_created'] is False
assert r['official_peak_fraction'] is None
assert r['static_source_object_sha256'] == b['object_sha256'] == sha(build / 'moe_fused_silu.cuda.o')
assert r['extension_sha256'] == b['extension_sha256'] == sha(build / 'glm52_moe_n64_prototype.so')
assert r['driver_sha256'] == sha(run / 'unit_n64_v2.py')
assert not (run / 'unit-n64-v1.log').exists() and not (run / 'unit-n64-v1.log.launcher.json').exists()
assert launcher['exit_code'] == 0 and launcher['command'][-1].endswith('unit_n64_v2.py')
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == r['uuid']
assert launcher['environment_overrides']['KBH_NUMERIC_STRESS'] == '1'
for name, expected in b['source_sha256'].items():
    assert r['source_sha256'][name] == expected == sha(problem / name), name
for name in ['reference.py', 'check.py', 'benchmark.py', 'problem.yaml', 'shapes.py']:
    assert sha(problem / name) == sha(parent / name), name
assert sha(parent / 'moe_fused_silu.cu') == b['parent_source_sha256']
assert b['timing_samples'] == 0 and b['candidate_created'] is False
assert b['compile_attempt_count'] == 1 and b['forward_count'] == 0
assert all(x['check_correctness_pass'] and x['output_finite']
           and x['dtype'] == 'torch.bfloat16' and x['shape'][1] == 4096
           for x in r['records'])
kinds = Counter(x['kind'] for x in r['records'])
assert kinds == {'reference_matched_numeric_case': 121, 'same_model_workspace_switch': 4,
                 'fresh_output_and_prior_output_preservation': 1,
                 'parameter_version_invalidation': 1,
                 'new_weight_address_invalidation': 1, 'load_state_dict_invalidation': 1,
                 'module_apply_invalidation': 1}
numeric = [x for x in r['records'] if x['kind'] == 'reference_matched_numeric_case']
assert len([x for x in numeric if x['route_alteration'] is None]) == 117
assert len([x for x in numeric if x['seed'] == 987]) == 4
assert len({(x['T'], x['seed'], x['stress']) for x in numeric}) == 121
assert set(x['T'] for x in numeric) == {1, 2, 127, 128, 129, 191, 192, 193, 511, 512, 1000, 4096, 4127}
assert Counter(x['stress'] for x in numeric) == {'nominal': 43, 'small_hidden': 39, 'large_hidden': 39}
assert sum(x['route_alteration'] == 'zero_negative_duplicate_inactive' for x in numeric) == 4
assert all(x['routed_work_rows'] == x['T'] * 8 and x['t1_zero_padded_rows_counted_as_work'] == 0
           for x in numeric)
assert (run / 'unit-n64-v2.log').is_file()
parent_source = (parent / 'moe_fused_silu.cu').read_text()
actual_source = (problem / 'moe_fused_silu.cu').read_text()
old_pybind = [line for line in parent_source.splitlines() if 'm.def("forward"' in line]
new_pybind = [line for line in actual_source.splitlines() if 'm.def("forward"' in line]
assert len(old_pybind) == len(new_pybind) == 1
expected = parent_source.replace('GemmShape<128, 128, 32>', 'GemmShape<128, 64, 32>').replace(
    old_pybind[0], new_pybind[0])
assert expected == actual_source
assert parent_source.count('GemmShape<128, 128, 32>') == 2
assert actual_source.count('GemmShape<128, 64, 32>') == 2
assert 'GemmShape<128, 128, 32>' not in actual_source
assert 'workspace.lda[e] = 4096;' in actual_source
diff = run / 'source-diff-v1.txt'
assert not diff.exists()
diff.write_text(''.join(difflib.unified_diff(parent_source.splitlines(True),
    actual_source.splitlines(True), fromfile=str(parent / 'moe_fused_silu.cu'),
    tofile=str(problem / 'moe_fused_silu.cu'))))
trajectory = sha(project / 'observability/trajectory.json')
assert trajectory == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r068-v1.json'
observation = project / 'observability/iterations/round-068-n64-local-numerical-admission-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
         for p in sorted(run.iterdir()) if p.is_file() and p.name not in {manifest.name, iteration.name}}
files['build-n64-sm120-v1/moe_fused_silu.cuda.o'] = {
    'bytes': (build / 'moe_fused_silu.cuda.o').stat().st_size, 'sha256': sha(build / 'moe_fused_silu.cuda.o')}
files['build-n64-sm120-v1/glm52_moe_n64_prototype.so'] = {
    'bytes': (build / 'glm52_moe_n64_prototype.so').stat().st_size, 'sha256': sha(build / 'glm52_moe_n64_prototype.so')}
for name in ['moe_fused_silu.cu', 'solution.py', 'reference.py', 'check.py',
             'benchmark.py', 'problem.yaml', 'shapes.py']:
    files['prototype/' + name] = {'bytes': (problem / name).stat().st_size, 'sha256': sha(problem / name)}
manifest_record = {
    'kind': 'r068_n64_local_numerical_and_cache_admission', 'created_utc': datetime.now(timezone.utc).isoformat(),
    'round': 68, 'files': files, 'device_uuid': r['uuid'], 'device_name': r['device_name'],
    'sm_count': r['sm_count'], 'device_capability': r['device_capability'],
    'cuda_sha256': r['source_sha256']['moe_fused_silu.cu'],
    'object_sha256': r['static_source_object_sha256'], 'extension_sha256': r['extension_sha256'],
    'executed_driver_sha256': r['driver_sha256'],
    'unexecuted_unit_n64_v1_sha256': files['unit_n64_v1.py']['sha256'],
    'status': 'local_numerical_cache_observed_not_promoted',
    'actual_n64_forwards': 131, 'local_reference_matched_records': 130,
    'record_kinds': kinds, 'native54_passed': None, 'memory_safety_checked': False,
    'timing_admitted': False, 'formal_timing_samples': 0, 'candidate_created': False,
    'official_correctness_records': 0, 'official_peak_fraction': None,
    'official_trajectory_sha256': trajectory, 'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem, 'project': str(project.relative_to(root)),
    'round': 68, 'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '新N64 grouped CUTLASS对象通过本地数值/缓存准入，尚未测量性能',
    'summary': '独立于冻结N192构造N64：仅两处TB_N 128->64及module说明改变，warp-N64、完整K/top-k/shared与BF16/FP32 accum保持。hash绑定的真实SO完成131个forward，130条显式reference-matched检查全过，其中包括13种shape×三seed×三stress、4个特殊route实例与输出独立、workspace/权重状态失效。静态两grouped kernels各254 registers，STACK/LOCAL=0；不含speed结论。',
    'workload': '指定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120/188 SM。真实state_dict参数，BF16输入输出、FP32 accumulation、八routed+shared，T=1只计真实routing rows。13 Ts包围64/128/192 tile边界并包含4096/4127，三官方stress/tolerance函数，共117个shape-seed-stress条目再加4特殊route、9状态/输出检查。零timing。',
    'status': 'observed', 'comparison_key': None, 'baseline_id': None,
    'metrics': {'peak_fraction': None, 'local_reference_matched_records': 130,
                'actual_n64_forwards': 131, 'tb_token_tile': 64},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'H40只获本地数值/状态准入：N64不是已经被拒绝的N192，也不是生产candidate。下一步独立运行未修改native六shape×三seed×三stress及九route/state audit；不含T=8192的本轮不得替代native。memory-safety和同频计时仍未完成，绝不创建C011或官方点。',
    'limitations': '本地列表没有8192，不是native54/官方分数。131次forward与130条检查差一为preservation测试故意污染的首份输出。输出绝对误差按官方case tolerance，不能一律对照nominal 0.08。无N64 memcheck、动态bandwidth/cache/stall/occupancy、clock或timing数据。资源数目仅静态。保存了未执行v1 driver和两次host-preparation失败记录，未重跑gate。官方最佳仍0.0967。knowledge_uses为空，未用其他模型trace、commit/push。',
    'stages': [
        {'name': 'independent_n64_source_and_sm120_build', 'status': 'completed'},
        {'name': 'static_resource_and_sass_attached', 'status': 'completed'},
        {'name': 'local_reference_matched_shape_stress_cache_gate', 'status': 'completed'},
        {'name': 'host_preparation_mistakes_preserved', 'status': 'completed'},
        {'name': 'native54_and_nine_audits', 'status': 'pending'},
        {'name': 'memory_safety_timing_and_official_score', 'status': 'not_admitted'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md', run / 'host-preparation-v1.md',
        run / 'prepare_n64_v1.py', run / 'build-result-v1.json',
        run / 'audit_static_n64_v1.py', run / 'resource-audit-v1.json',
        run / 'n64-resource-sm120-v1.log', run / 'n64-sass-sm120-v1.log',
        run / 'unit_n64_v2.py', run / 'unit-result-v1.json',
        run / 'unit-n64-v2.log', run / 'unit-n64-v2.log.launcher.json', run / 'source-diff-v1.txt',
        problem / 'moe_fused_silu.cu', problem / 'solution.py',
        build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n64_prototype.so',
    ]],
    'hypothesis': '若N64降低低route-count expert的token padding，可能改善中小shape，但会增加大expert tile/reload成本；本轮仅验证其数值/状态可行性。不能从逻辑padding或static resources推断速度；需逐shape真实对比。',
    'formal_correctness_records': 130, 'official_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': trajectory, 'evidence_manifest_sha256': sha(manifest),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
assert '51?' not in record['workload'] and '不，' not in record['workload']
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 68, 'actual_n64_forwards': 131, 'reference_matched_records': 130,
                  'source_object_driver_binding_verified': True, 'timing_samples': 0,
                  'candidate_created': False, 'manifest_sha256': sha(manifest),
                  'dashboard_input_sha256': sha(iteration)}, indent=2))

"""Close R057-v1 at its real static stack failure; no unit/H20 or official point."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / 'source-audit-v1.json').read_text())
static = json.loads((run / 'compile-resource-v1.json').read_text())
placement = json.loads((run / 'placement-v1.json').read_text())
assert not static['passed'] and not static['gates']['no_stack_or_local_spill']
assert static['resources_api']['num_regs'] == 40
assert static['resources_api']['theoretical_max_active_blocks_per_sm'] == 6
assert static['resources_api']['local_bytes'] == 8
assert static['cuobjdump_resource_usage']['fused']['stack'] == 8
assert static['cuobjdump_resource_usage']['fused']['local'] == 0
assert len(static['fused_hmma_records']) == 8
assert len(static['w1_128bit_load_instructions']) == 2
assert len(static['grid_membar_instructions']) == 3
assert static['forward_calls'] == static['formal_correctness_records'] == static['formal_timing_samples'] == 0
assert not static['unit_executed'] and static['official_peak_fraction'] is None
assert not (run / 'synchronization-result-v1.json').exists()
assert not (run / 'unit-v1-result.json').exists() and not (run / 'probe-v1.json').exists()
assert not (run / 'registration-input-v1.json').exists()
assert not (run / 'evidence-manifest-v1.json').exists()
assert audit['workspace_bytes'] == 626688
assert audit['w2_union_k'] == 2048
assert len(audit['w1_and_w2_virtual_to_physical_mapping']) == 1152
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256']
for name, code in (('placement-v1.log', 1), ('placement-v2.log', 2), ('placement-v3.log', 1),
                   ('placement-v4.log', 1), ('placement-v5.log', 0),
                   ('generate-canonical-v1.log', 1), ('generate-canonical-v2.log', 0),
                   ('prepare-and-verify-sources-v1.log', 1), ('prepare-and-verify-sources-v2.log', 1),
                   ('prepare-and-verify-sources-v3.log', 0), ('derive-inspect-v1.log', 1),
                   ('derive-inspect-v2.log', 1), ('inspect-build-v1.log', 1)):
    assert json.loads((run / (name + '.launcher.json')).read_text())['exit_code'] == code, name
sass = (run / 'sass-unit-v1.txt').read_text()
stack_stores = [row.strip() for row in sass.splitlines() if re.search(r'\bSTL\.', row)]
stack_loads = [row.strip() for row in sass.splitlines() if re.search(r'\bLDL\.', row)]
assert len(stack_stores) == 1 and len(stack_loads) == 6
assert [item['smid_count_by_ctas'] for item in placement['observations']] == [{'3': 176, '4': 12}, {'6': 188}]
assert placement['not_a_gemm_candidate'] and placement['not_official_score']
parent_path = run.parent / 'r056-t1-mma-cooperative-full-w1/evidence-manifest-v1.json'
parent = json.loads(parent_path.read_text())
assert sha(parent_path) == 'a35ddb51f37a49176389fada147970764a685ac15b0f81d65e33a8f417ea4c0b'
assert not parent['passed'] and parent['file_count'] == 64
for relative, item in parent['files'].items():
    path = root / relative
    assert path.is_file() and path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], relative
exclude = {'evidence-manifest-v1.json', 'close-static-failure-v1.log',
           'close-static-failure-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
        if path.name not in exclude:
            files[str(path.relative_to(root))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
record_id = 'round-057-t1-mma-cooperative-balanced-w2-01'
assert not (project / 'observability/iterations' / (record_id + '.json')).exists()
manifest = {
    'created_at': datetime.now(timezone.utc).isoformat(), 'round': 57, 'id': record_id,
    'status': 'failed_static_stack_no_unit_or_h20', 'passed': False,
    'failure_stage': 'static_stack_gate',
    'reason': 'Real R057-v1 SM120 cooperative object has one STL.64 and six LDL.64 stack operations; the preregistered zero-stack gate fails.',
    'source': audit, 'placement': placement, 'static': static,
    'actual_stack_stores': stack_stores, 'actual_stack_loads': stack_loads,
    'parent': {'manifest_sha256': sha(parent_path), 'files_revalidated': len(parent['files']),
               'changed_or_missing_files': []},
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'native54_completed': False, 'memcheck_completed': False,
    'nine_audits_completed': False, 'official_six_shape_completed': False,
    'hardware_counter_measured': False, 'active_occupancy_utilization_measured': False,
    'knowledge_uses': [], 'other_models_or_website_optimization_traces_used': False,
    'file_count': len(files), 'files': files,
}
(run / 'evidence-manifest-v1.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
canonical = [str(((root if kind == 'unit' else project) / path).relative_to(root))
             for kind, path in audit['canonical'].items()]
assert sha(parent_path) == 'a35ddb51f37a49176389fada147970764a685ac15b0f81d65e33a8f417ea4c0b'
record = {
    'schema_version': 1, 'id': record_id, 'project': str(project.relative_to(root)), 'round': 57,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'W2双K-half的1128-CTA映射：40寄存器但8-byte stack，静态门限失败',
    'summary': (
        '独立placement microkernel实际观察576 CTA覆盖188 SMID（176个SM各3、12个各4），'
        '1128 CTA则188个SM各6；这不是GEMM实测active occupancy。H29保留W1，'
        '构造576输出tile×两个完整K=1024 half的1152个W2 virtual tiles，FP32 low+high再BF16 down后fixed-route combine。'
        '源冻结和完整映射/protocol审计通过，但真实SM120对象虽40 registers、理论6 CTA/SM、8条HMMA及两条128-bit loads，'
        '仍有8-byte stack（1次STL.64和6次LDL.64），不满足零stack门限。未执行unit或H20，正式数值/计时=0。'
    ),
    'workload': (
        '仅独立microplacement和真实SM120编译/资源/SASS；未运行候选forward。'
        '构造上完整8 routed+shared、4096 W1 K、2048 W2 K、BF16和FP32 accumulate、三处真实grid.sync保留，'
        'workspace为626688 B，没有atomic reduction、cache或禁止量化。microkernel不是GEMM、正式timing或官方分数。'
    ),
    'status': 'failed', 'comparison_key': None,
    'baseline_id': 'round-056-t1-mma-cooperative-full-w1-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': (
        '严格保留R057-v1失败，不改40-register或zero-stack要求，不运行未过静态门限的候选来取局部成绩。'
        '下一候选预登记为缩短grid-group handle live range、每个同步点仍执行完整grid.sync，并重新独立编译/'
        '资源/SASS/动态unit/H20。不能使用本对象或placement宣称runtime正确或性能提升。'
    ),
    'limitations': (
        '正式correctness_records=0、formal_timing_samples=0，unit、native54、memcheck、9 audits和六shape未执行。'
        '没有官方peak fraction，不能保证两个K-half合并在任意数值上通过原tolerance。'
        'placement结果只针对10-register辅助microkernel，不能冒充GEMM硬件counter、DRAM带宽或利用率。'
        '辅助头文件、device初始化、size_t转换、源派生边界及主机审计失败日志全部保留。'
    ),
    'stages': [
        {'name': 'independent_576_1128_cooperative_placement_microprobe', 'status': 'completed'},
        {'name': 'canonical_frozen_source_and_complete_w2_half_mapping', 'status': 'completed'},
        {'name': 'real_sm120_registers_theoretical_occupancy_hmma_and_grid_sites', 'status': 'completed'},
        {'name': 'zero_stack_and_local_gate', 'status': 'failed'},
        {'name': 'unit_and_h20', 'status': 'skipped'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': sorted(set(list(files) + canonical + [str((run / 'evidence-manifest-v1.json').relative_to(root))])),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': '完整W2 K-half负载均衡的候选源可以通过映射审计，但R057-v1实际对象因8-byte stack未获得执行许可。',
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'profile_formal_timing_samples': 0, 'profile_custom_kernel_observations': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'evidence_manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
}
assert all((root / path).is_file() for path in record['evidence'])
(run / 'registration-input-v1.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')


def logged(name, args):
    result = subprocess.run(['python', str(project / 'benchmarks/tools/run_logged.py'),
                             '--log', str(run / name), '--', *args], cwd=root, check=False).returncode
    assert result == json.loads((run / (name + '.launcher.json')).read_text())['exit_code']
    return result


iteration = project / 'observability/iterations' / (record_id + '.json')
trajectory = project / 'observability/trajectory.json'
artifact = root / 'dashboard/artifacts/dashboard.html'
assert sha(trajectory) == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
assert logged('dashboard-record-v1.log', ['python', '-m', 'dashboard', 'record', 'iteration', '--input',
                                          str(run / 'registration-input-v1.json')]) == 0
registered = json.loads(iteration.read_text())
for key in ('id', 'round', 'status', 'metrics', 'evidence', 'knowledge_uses'):
    assert registered[key] == record[key]
assert registered['status'] == 'failed' and registered['metrics']['peak_fraction'] is None
assert registered['formal_correctness_records'] == registered['formal_timing_samples'] == 0
assert record_id not in trajectory.read_text()
check_exit = logged('dashboard-check-v1.log', ['python', '-m', 'dashboard', 'check'])
check = json.loads((run / 'dashboard-check-v1.log').read_text())
own_warnings = [warning for warning in check['warnings'] if record_id in warning]
assert not own_warnings
assert logged('dashboard-export-v1.log', ['python', '-m', 'dashboard', 'export', '--output', str(artifact)]) == 0
assert record_id in artifact.read_text()
assert sha(trajectory) == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
result = {'id': record_id, 'status': 'failed_static_stack_no_unit_or_h20',
          'iteration_sha256': sha(iteration), 'trajectory_sha256': sha(trajectory),
          'check_exit_code': check_exit, 'check_summary': {key: check[key] for key in ('projects', 'iterations', 'knowledge', 'changes')},
          'own_warnings': own_warnings, 'raw_warning_count': len(check['warnings']),
          'html_contains_record': True, 'official_point_added': False,
          'formal_correctness_records': 0, 'formal_timing_samples': 0,
          'graphical_click_test_performed': False, 'browser_service_verified': False,
          'manifest_files': len(files), 'parent_files_revalidated': len(parent['files'])}
(run / 'closeout-result-v1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False, indent=2))

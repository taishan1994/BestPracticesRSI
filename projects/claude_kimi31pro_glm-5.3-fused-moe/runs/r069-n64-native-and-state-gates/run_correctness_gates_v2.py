"""Scoped N64 native-check then independent audit, with no timing/benchmark command."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r069-n64-native-and-state-gates'
prior = project / 'runs/r068-n64-local-admission'
source = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
native = run / 'native_problem'
build = prior / 'build-n64-sm120-v1'
audit_dir = run / 'audit-v2'
result_path = run / 'gate-result-v2.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(prior / 'evidence-manifest-v1.json') == 'fb0605f86e692eb0468b1d004c67996dbc2ac1bb65a7d7355c2308180b7a5544'
local = json.loads((prior / 'unit-result-v1.json').read_text())
assert local['status'] == 'passed' and local['forward_count'] == 131 and local['timing_samples'] == 0
assert sha(build / 'moe_fused_silu.cuda.o') == local['static_source_object_sha256']
assert sha(build / 'glm52_moe_n64_prototype.so') == local['extension_sha256']
assert os.environ.get('CUDA_VISIBLE_DEVICES') == local['uuid']
assert Path(os.environ['KERNELBENCH_BUILD_DIR']).resolve() == build.resolve()
names = ('solution.py', 'moe_fused_silu.cu', 'reference.py', 'check.py', 'benchmark.py',
         'problem.yaml', 'shapes.py')
original_hashes = {name: sha(source / name) for name in names}
assert original_hashes == local['source_sha256']
# Preserve the zero-forward v1 clone and failed evidence. The unchanged checker is
# invoked by its original absolute path so REPO_ROOT resolves to the project; cwd remains
# the fresh native_problem for problem.yaml/source collection and its output sidecars.
# Python solution/reference imports then use the unchanged original problem and exact SO.
assert native.is_dir() and not audit_dir.exists() and not result_path.exists()
assert not (native / 'cuda_language.json').exists()
assert not (native / 'framework.txt').exists()
frozen = {name: sha(native / name) for name in names}
assert frozen == original_hashes
(run / 'frozen-sources-v2.json').write_text(json.dumps(frozen, indent=2) + '\n')
dependency_names = (
    'src/eval/correctness.py', 'src/eval/cuda_language.py',
    'src/eval/numeric_stress.py', 'src/eval/roofline.py', 'src/eval/timing.py',
    'src/hardware/__init__.py', 'src/hardware/rtx_pro_6000.py',
    'tools/audit_moe.py',
)
benchmarks = native.parents[2] / 'benchmarks'
assert benchmarks == project / 'benchmarks'
dependencies = {name: sha(benchmarks / name) for name in dependency_names}
(run / 'official-dependencies-v2.json').write_text(json.dumps(dependencies, indent=2) + '\n')
stages = []
report = {
    'kind': 'r069_scoped_n64_correctness_no_timing_fixed_host_import_path', 'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'running', 'native_check_passed': False, 'independent_audit_passed': False,
    'native_case_count': 0, 'independent_audit_case_count': 0,
    'native_shapes_in_order': [4096, 4127, 1, 8192, 512, 1000],
    'native_seeds': [42, 123, 456], 'native_stresses': ['nominal', 'small_hidden', 'large_hidden'],
    'device_uuid': local['uuid'], 'source_sha256': frozen, 'official_dependency_sha256': dependencies,
    'object_sha256': local['static_source_object_sha256'], 'extension_sha256': local['extension_sha256'],
    'stages': stages, 'timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'memory_safety_executed': False, 'memory_safety_admitted_by_this_round': False,
    'timing_admitted': False, 'kernelbench_build_dir': str(build),
}

def guard():
    assert {name: sha(native / name) for name in names} == frozen
    assert {name: sha(source / name) for name in names} == original_hashes
    assert {name: sha(benchmarks / name) for name in dependency_names} == dependencies
    assert sha(build / 'moe_fused_silu.cuda.o') == local['static_source_object_sha256']
    assert sha(build / 'glm52_moe_n64_prototype.so') == local['extension_sha256']
    assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'

def execute(name, command, cwd, output):
    guard()
    assert Path(command[1]).name != 'benchmark.py'
    assert 'benchmark.py' not in command
    entry = {'name': name, 'command': command, 'cwd': str(cwd),
             'started_at': datetime.now(timezone.utc).isoformat(), 'status': 'running',
             'exit_status': None, 'log': str(output)}
    stages.append(entry)
    print(json.dumps(entry), flush=True)
    started = time.monotonic()
    with output.open('x') as log:
        log.write('$ ' + shlex.join(command) + '\n')
        log.flush()
        code = subprocess.call(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    entry.update(status='completed' if code == 0 else 'failed', exit_status=code,
                 finished_at=datetime.now(timezone.utc).isoformat(),
                 wall_seconds_bookkeeping_only=time.monotonic() - started)
    print(json.dumps(entry), flush=True)
    guard()
    assert code == 0, f'{name} failed: {output}'
    return entry

try:
    guard()
    namespace = {'__builtins__': {}}
    exec(compile(ast.parse((native / 'shapes.py').read_text()), native / 'shapes.py', 'exec'), namespace)
    assert [shape['T'] for shape in namespace['SHAPES']] == [4096, 4127, 1, 8192, 512, 1000]
    execute('unchanged_native_full_six_shape_check', [sys.executable, str(source / 'check.py')],
            native, run / 'native-check-v2.log')
    assert (run / 'native-check-v2.log').read_text().splitlines()[-1] == 'PASS'
    native_report = json.loads((native / 'cuda_language.json').read_text())
    assert native_report['ok'] is True
    report.update(native_check_passed=True, native_case_count=54,
                  native_language_report=native_report)
    audit_dir.mkdir()
    execute('independent_nine_route_state_audit', [sys.executable, str(benchmarks / 'tools/audit_moe.py'),
            '--problem', str(source), '--output', str(audit_dir / 'audit.json')],
            native, audit_dir / 'audit.log')
    audit = json.loads((audit_dir / 'audit.json').read_text())
    assert audit['kind'] == 'independent_route_state_audit' and audit['passed'] is True
    assert audit['device'] == local['device_name'] and len(audit['results']) == 9
    assert all(x['passed'] and x['finite'] for x in audit['results'])
    expected_names = ['covered_tail', 'single_token_single_expert', 'skew_all_routes_one_expert',
                      'empty_expert_255', 'same_address_changed_values', 'new_address_same_values',
                      'new_request_preserves_old_output', 'same_address_changed_weight', 'new_address_new_weight']
    assert [x['case'] for x in audit['results']] == expected_names
    assert (audit_dir / 'audit.log').read_text().splitlines()[-1] == 'PASS: 9 route/state cases'
    report.update(independent_audit_passed=True, independent_audit_case_count=9,
                  status='native_and_state_gates_passed_no_timing')
except BaseException as error:
    report.update(status='failed', error_type=type(error).__name__, error=str(error))
    raise
finally:
    guard()
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    report['official_trajectory_sha256'] = sha(project / 'observability/trajectory.json')
    result_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({k: report[k] for k in ['status', 'native_check_passed', 'native_case_count',
                  'independent_audit_passed', 'independent_audit_case_count',
                  'timing_samples', 'candidate_created', 'official_peak_fraction']}, indent=2))

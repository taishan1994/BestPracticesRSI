"""Prepare revised host invocation after zero-forward import-path failure."""
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r069-n64-native-and-state-gates'
source = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
failed = json.loads((run / 'gate-result-v1.json').read_text())
assert failed['status'] == 'failed' and failed['native_case_count'] == 0
assert failed['independent_audit_case_count'] == 0 and failed['timing_samples'] == 0
assert 'ModuleNotFoundError: No module named \'src\'' in (run / 'native-check-v1.log').read_text()
assert not (run / 'audit').exists() and not (run / 'native_problem/cuda_language.json').exists()
script = (run / 'run_correctness_gates_v1.py').read_text()
old_preparation = '''assert not native.exists() and not audit_dir.exists() and not result_path.exists()
native.mkdir()
for name in names:
    shutil.copy2(source / name, native / name)
frozen = {name: sha(native / name) for name in names}
'''
new_preparation = '''# Preserve the zero-forward v1 clone and failed evidence. The unchanged checker is
# invoked by its original absolute path so REPO_ROOT resolves to the project; cwd remains
# the fresh native_problem for problem.yaml/source collection and its output sidecars.
# Python solution/reference imports then use the unchanged original problem and exact SO.
assert native.is_dir() and not audit_dir.exists() and not result_path.exists()
assert not (native / 'cuda_language.json').exists()
assert not (native / 'framework.txt').exists()
frozen = {name: sha(native / name) for name in names}
'''
assert old_preparation in script
script = script.replace(old_preparation, new_preparation)
script = script.replace("run / 'audit'", "run / 'audit-v2'")
script = script.replace("gate-result-v1.json", "gate-result-v2.json")
script = script.replace('frozen-sources-v1.json', 'frozen-sources-v2.json')
script = script.replace('official-dependencies-v1.json', 'official-dependencies-v2.json')
script = script.replace('native-check-v1.log', 'native-check-v2.log')
script = script.replace("[sys.executable, 'check.py']", "[sys.executable, str(source / 'check.py')]")
script = script.replace("'--problem', str(native)", "'--problem', str(source)")
script = script.replace('r069_scoped_n64_correctness_no_timing',
                        'r069_scoped_n64_correctness_no_timing_fixed_host_import_path')
assert script.count('str(source / \'check.py\')') == 1
assert "'--problem', str(native)" not in script
assert not (run / 'gate-result-v2.json').exists()
assert not (run / 'native-check-v2.log').exists()
assert not (run / 'native-check-v2.log.launcher.json').exists()
assert not (run / 'run_correctness-gates-v2.py').exists()
assert not (run / 'gates-v2.log').exists()
out = run / 'run_correctness_gates_v2.py'
out.write_text(script)
compile(script, str(out), 'exec')
print(json.dumps({'output': str(out), 'sha256': sha(out),
                  'native_case_count_before_retry': 0, 'forward_count_before_retry': 0,
                  'original_problem_unchanged': True, 'benchmark_invoked': False}, indent=2))

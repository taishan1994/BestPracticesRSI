"""Compile the frozen R058 object and independently inspect grid synchronization."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent = run.parent / 'r057-t1-mma-cooperative-balanced-w2'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent_static = json.loads((parent / 'compile-resource-v1.json').read_text())
assert not parent_static['passed'] and parent_static['resources_api']['local_bytes'] == 8
inspect_text = (parent / 'inspect-build-v1.py').read_text()
for old, new in (('R057', 'R058'), ('H29', 'H30'), ("'round': 57", "'round': 58"),
                 ('parent_r056_cuda_sha256', 'parent_r057_cuda_sha256'),
                 ("'r056-t1-mma-cooperative-full-w1/cuda-source-v1.cu'",
                  "'r057-t1-mma-cooperative-balanced-w2/cuda-source-v1.cu'"),
                 ('t1_packed_mma_cooperative_balanced_w2_probe', 't1_packed_mma_cooperative_grid_lifetime_probe'),
                 ('t1_bf16_mma_cooperative_balanced_w2_v1', 't1_bf16_mma_cooperative_grid_lifetime_v1'),
                 ('build-unit-v1', 'build-unit-v2'), ('sass-unit-v1.txt', 'sass-unit-v2.txt'),
                 ('resource-usage-unit-v1.txt', 'resource-usage-unit-v2.txt'),
                 ('elf-unit-v1.txt', 'elf-unit-v2.txt'), ('phase-sass-v1.txt', 'phase-sass-v2.txt'),
                 ('compile-resource-v1.json', 'compile-resource-v2.json')):
    assert old in inspect_text, old
    inspect_text = inspect_text.replace(old, new)
(run / 'inspect-build-v2.py').write_text(inspect_text)
semantic_text = (parent / 'verify-synchronization-paths-v1.py').read_text()
for old, new in (('compile-resource-v1.json', 'compile-resource-v2.json'),
                 ('sass-unit-v1.txt', 'sass-unit-v2.txt'),
                 ('synchronization-result-v1.json', 'synchronization-result-v2.json')):
    semantic_text = semantic_text.replace(old, new)
for old, new in (('R057', 'R058'), ("'round': 57", "'round': 58")):
    assert old in semantic_text, old
    semantic_text = semantic_text.replace(old, new)
(run / 'verify-synchronization-paths-v2.py').write_text(semantic_text)
for script in run.glob('*.py'):
    ast.parse(script.read_text(), filename=str(script))


def logged(name, args):
    result = subprocess.run(['python', str(project / 'benchmarks/tools/run_logged.py'),
                             '--log', str(run / name), '--', *args], cwd=root, check=False).returncode
    assert result == json.loads((run / (name + '.launcher.json')).read_text())['exit_code']
    return result


status = logged('inspect-build-v2.log', ['python', str(run / 'inspect-build-v2.py')])
semantic_status = None
if status == 0:
    semantic_status = logged('verify-synchronization-paths-v2.log',
                             ['python', str(run / 'verify-synchronization-paths-v2.py')])
if semantic_status != 0:
    raise SystemExit(1)
print(json.dumps({'round': 58, 'source_sha256': json.loads((run / 'source-audit-v1.json').read_text())['source_sha256'],
                  'inspect_exit': status, 'semantic_exit': semantic_status,
                  'forward_calls': 0, 'unit_executed': False}, indent=2))

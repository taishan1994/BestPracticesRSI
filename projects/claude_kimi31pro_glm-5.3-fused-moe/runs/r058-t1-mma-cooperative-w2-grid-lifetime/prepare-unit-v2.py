"""Freeze the independently justified R058 unit-half-reference shape repair."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import copy
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
prior = json.loads((run / 'source-audit-v2.json').read_text())
static = json.loads((run / 'compile-resource-v2.json').read_text())
semantic = json.loads((run / 'synchronization-result-v4.json').read_text())
launcher = json.loads((run / 'unit-v2.log.launcher.json').read_text())
text = (run / 'unit-v2.log').read_text()
assert launcher['exit_code'] == 1
assert 'RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x2048 and 1024x4096)' in text
assert 'Ran 1 test in ' in text and 'FAILED (errors=1)' in text
assert static['passed'] and semantic['passed']
assert semantic['object_sha256'] == static['build']['artifacts']['object']['sha256']
canonical = root / prior['canonical']['unit']
old_unit = run / prior['frozen']['unit']
old_text = old_unit.read_text()
new_text = canonical.read_text()
ast.parse(new_text, filename=str(canonical))
expected_text = old_text.replace(
    '"""R057 balanced-W2 cooperative four-phase fragment, dependency, repeatability and dynamic-route checks."""',
    '"""R058 balanced-W2 cooperative four-phase fragment, dependency, repeatability and dynamic-route checks."""')
expected_text = expected_text.replace(
    'default_build = project / "runs/r058-t1-mma-cooperative-w2-grid-lifetime/build-unit-v1"',
    'default_build = project / "runs/r058-t1-mma-cooperative-w2-grid-lifetime/build-unit-v2"')
expected_text = expected_text.replace(
    'expected_part = expected_hidden[route:route+1].float() @ source[split*i//2:(split+1)*i//2].float()',
    'expected_part = (expected_hidden[route:route+1, split*i//2:(split+1)*i//2].float()\n'
    '                                     @ source[split*i//2:(split+1)*i//2].float())')
assert new_text == expected_text, 'Only the declared unit host-reference/path/docstrings may differ'
assert sha(old_unit) == prior['source_sha256']['unit_sha256']
for kind in ('cuda', 'driver'):
    path = project / prior['canonical'][kind]
    assert sha(path) == sha(run / prior['frozen'][kind]) == prior['source_sha256'][kind + '_sha256']
for asset in static['build']['artifacts'].values():
    path = run / asset['path']
    assert path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256']
frozen = run / 'unit-source-v2.py'
assert not frozen.exists()
frozen.write_text(new_text)
assert sha(frozen) == sha(canonical)
report = copy.deepcopy(prior)
report.update({
    'created_at': datetime.now(timezone.utc).isoformat(),
    'parent_source_audit_v2_sha256': sha(run / 'source-audit-v2.json'),
    'revision': 'R058-v2 driver plus independent unit W2 hidden-half shape repair and correct default build path',
    'unit_v1_failure': {
        'log': 'unit-v2.log', 'launcher_sha256': sha(run / 'unit-v2.log.launcher.json'),
        'exit_code': 1, 'failure_type': 'independent host reference matmul shape error',
        'tests_run': 1, 'tests_passed': 0, 'cuda_forward_calls_before_failure': 1,
        'repair': 'Slice expected_hidden K into the same [0,1024) or [1024,2048) interval as source W2; no tolerance change',
        'formal_correctness_records': 0, 'formal_timing_samples': 0},
    'unit_reference_half_k_slices_match_w2': True,
    'official_correctness_and_timing_regions_unchanged': True,
    'original_object_reused_without_recompile': True,
    'original_object_sha256': semantic['object_sha256'],
    'unit_source_v1_sha256_preserved': prior['source_sha256']['unit_sha256'],
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'unit_executed': False, 'forward_calls': 0,
})
report['frozen']['unit'] = 'unit-source-v2.py'
report['source_sha256']['unit_sha256'] = sha(frozen)
output = run / 'source-audit-v3.json'
assert not output.exists()
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
checker = run / 'verify-synchronization-paths-v5.py'
checker_text = (run / 'verify-synchronization-paths-v4.py').read_text()
for previous, replacement in (("'source-audit-v2.json'", "'source-audit-v3.json'"),
                              ("'synchronization-result-v4.json'", "'synchronization-result-v5.json'")):
    assert checker_text.count(previous) == 1
    checker_text = checker_text.replace(previous, replacement)
assert not checker.exists()
checker.write_text(checker_text)
ast.parse(checker_text, filename=str(checker))
print(json.dumps({'passed': True, 'scope': 'unit host-reference repair; no official protocol change',
                  'new_unit_sha256': sha(frozen), 'object_sha256': semantic['object_sha256'],
                  'unit_v2_tests_with_errors': 1, 'unit_v2_forward_calls': 1,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'official_peak_fraction': None, 'knowledge_uses': []}, indent=2))

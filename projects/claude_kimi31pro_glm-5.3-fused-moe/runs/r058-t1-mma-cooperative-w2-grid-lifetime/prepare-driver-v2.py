"""Freeze the R058 host-docstring-only driver repair; preserve all v1 evidence."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import copy
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = json.loads((run / 'source-audit-v1.json').read_text())
static = json.loads((run / 'compile-resource-v2.json').read_text())
semantic = json.loads((run / 'synchronization-result-v3.json').read_text())
unit_log = (run / 'unit-v1.log').read_text()
launcher = json.loads((run / 'unit-v1.log.launcher.json').read_text())
assert launcher['exit_code'] == 1
assert 'SyntaxError: from __future__ imports must occur at the beginning of the file' in unit_log
assert 'Ran ' not in unit_log and 'test_fragment_mapping' not in unit_log
assert static['passed'] and semantic['passed']
assert static['forward_calls'] == semantic['forward_calls'] == 0
assert static['formal_correctness_records'] == semantic['formal_correctness_records'] == 0
assert static['formal_timing_samples'] == semantic['formal_timing_samples'] == 0
canonical = project / old['canonical']['driver']
old_driver = run / old['frozen']['driver']
old_text = old_driver.read_text()
new_text = canonical.read_text()
ast.parse(new_text, filename=str(canonical))
assert sha(old_driver) == old['source_sha256']['driver_sha256']
assert new_text[new_text.index('from __future__ import annotations'):] == old_text[old_text.index('from __future__ import annotations'):]
assert new_text.count('from __future__ import annotations') == 1
assert new_text.index('from __future__ import annotations') < new_text.index('import argparse')
for kind in ('cuda', 'unit'):
    path = (root if kind == 'unit' else project) / old['canonical'][kind]
    assert sha(path) == sha(run / old['frozen'][kind]) == old['source_sha256'][kind + '_sha256']
assert sha(project / old['canonical']['cuda']) == static['source_sha256']['cuda_sha256']
assert semantic['object_sha256'] == static['build']['artifacts']['object']['sha256']
for asset in static['build']['artifacts'].values():
    path = run / asset['path']
    assert path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256']
frozen = run / 'driver-source-v2.py'
assert not frozen.exists()
frozen.write_text(new_text)
assert sha(frozen) == sha(canonical)
assert 'def timed(function, flush):' in new_text and 'for _ in range(10):' in new_text
assert 'for _ in range(15):' in new_text and 'flush.zero_()' in new_text
assert 'for seed in (42, 123, 456):' in new_text
assert '<= 0.90' in new_text and '<= 0.35' in new_text
report = copy.deepcopy(old)
report.update({
    'created_at': datetime.now(timezone.utc).isoformat(),
    'parent_source_audit_v1_sha256': sha(run / 'source-audit-v1.json'),
    'revision': 'R058-v2 host-only removal of an extra pre-future docstring; CUDA and unit unchanged',
    'driver_v1_failure': {
        'log': 'unit-v1.log', 'launcher_sha256': sha(run / 'unit-v1.log.launcher.json'),
        'exit_code': 1, 'failure_type': 'SyntaxError', 'tests_run': 0, 'forward_calls': 0,
        'formal_correctness_records': 0, 'formal_timing_samples': 0},
    'post_future_driver_bytes_unchanged': True,
    'official_correctness_and_timing_regions_unchanged': True,
    'original_object_reused_without_recompile': True,
    'original_object_sha256': semantic['object_sha256'],
    'driver_source_v1_sha256_preserved': old['source_sha256']['driver_sha256'],
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'unit_executed': False, 'forward_calls': 0,
})
report['frozen']['driver'] = 'driver-source-v2.py'
report['source_sha256']['driver_sha256'] = sha(frozen)
output = run / 'source-audit-v2.json'
assert not output.exists()
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
checker = (run / 'verify-synchronization-paths-v4.py')
text = (run / 'verify-synchronization-paths-v3.py').read_text()
for previous, replacement in (("'source-audit-v1.json'", "'source-audit-v2.json'"),
                              ("'synchronization-result-v3.json'", "'synchronization-result-v4.json'")):
    assert text.count(previous) == 1
    text = text.replace(previous, replacement)
assert not checker.exists()
checker.write_text(text)
ast.parse(text, filename=str(checker))
print(json.dumps({'passed': True, 'scope': 'host-only driver repair before any executed unit',
                  'old_driver_sha256': old['source_sha256']['driver_sha256'],
                  'new_driver_sha256': sha(frozen),
                  'cuda_sha256': old['source_sha256']['cuda_sha256'],
                  'unit_sha256': old['source_sha256']['unit_sha256'],
                  'object_sha256': semantic['object_sha256'], 'unit_v1_tests_run': 0,
                  'forward_calls': 0, 'formal_correctness_records': 0,
                  'formal_timing_samples': 0, 'official_peak_fraction': None,
                  'knowledge_uses': []}, indent=2))

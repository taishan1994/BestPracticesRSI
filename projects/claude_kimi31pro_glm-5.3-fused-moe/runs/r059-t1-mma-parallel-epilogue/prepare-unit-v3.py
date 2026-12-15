"""Complete helper rebinding after v2's already-completed host unit freeze."""
from pathlib import Path
import ast
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
audit = json.loads((run / 'source-audit-v2.json').read_text())
path = root / audit['canonical']['unit']
assert audit['supersedes'] == 'source-audit-v1.json'
assert hashlib.sha256(path.read_bytes()).hexdigest() == audit['source_sha256']['unit_sha256']
assert path.read_bytes() == (run / 'unit-source-v2.py').read_bytes()
assert not (run / 'build-unit-v1').exists() and not (run / 'compile-resource-v1.json').exists()
for source_name, expected_old, expected_new, target_name in (
        ('inspect-build-v1.py', 'source-audit-v1.json', 2, 'inspect-build-v2.py'),
        ('verify-synchronization-paths-v2.py', 'source-audit-v3.json', 1,
         'verify-synchronization-paths-v3.py')):
    text = (run / source_name).read_text()
    assert text.count(expected_old) == expected_new, (source_name, text.count(expected_old))
    assert text.count('source-audit-v2.json') == 0
    text = text.replace(expected_old, 'source-audit-v2.json')
    ast.parse(text, filename=target_name)
    target = run / target_name
    assert not target.exists()
    target.write_text(text)
print(json.dumps({'passed': True, 'source_audit': 'source-audit-v2.json',
                  'unit_sha256': audit['source_sha256']['unit_sha256'],
                  'helpers': ['inspect-build-v2.py', 'verify-synchronization-paths-v3.py'],
                  'v2_helpers_not_created': True, 'forward_calls': 0,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'candidate_created': False, 'official_peak_fraction': None, 'knowledge_uses': []}, indent=2))

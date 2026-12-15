"""Repair only R059 unit's stale extension tag and freeze source-audit v2.

No R059 CUDA object or forward exists. Keep broken unit v1 and all first helpers.
"""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
audit = json.loads((run / 'source-audit-v1.json').read_text())
assert audit['round'] == 59 and audit['forward_calls'] == 0
assert not (run / 'build-unit-v1').exists()
assert not (run / 'compile-resource-v1.json').exists()
path = root / audit['canonical']['unit']
text = path.read_text()
frozen_v1 = run / audit['frozen']['unit']
assert frozen_v1.read_text() == text
old = 'ext = probe.extension(os.environ.get("R059_TEST_BUILD_DIR", default_build), "mma8coopgridtime")'
new = 'ext = probe.extension(os.environ.get("R059_TEST_BUILD_DIR", default_build), "mma8parallelepilogue")'
assert text.count(old) == 1
text = text.replace(old, new)
assert 'mma8coopgridtime' not in text
text = text.replace('class T1MmaCooperativePhasesTest(', 'class T1MmaParallelEpilogueTest(')
ast.parse(text, filename=str(path))
# This is an explicit host-only repair of a newly-created unexecuted file, never
# replacement of an executed R058/R059 canonical CUDA or timing protocol.
path.write_text(text)
frozen_v2 = run / 'unit-source-v2.py'
assert not frozen_v2.exists()
frozen_v2.write_bytes(path.read_bytes())
sha = lambda item: hashlib.sha256(item.read_bytes()).hexdigest()
assert sha(path) == sha(frozen_v2)
new_audit = dict(audit)
new_audit['created_at'] = datetime.now(timezone.utc).isoformat()
new_audit['frozen'] = dict(audit['frozen'], unit='unit-source-v2.py')
new_audit['source_sha256'] = dict(audit['source_sha256'], unit_sha256=sha(path))
new_audit['supersedes'] = 'source-audit-v1.json'
new_audit['host_only_unit_repair'] = {
    'from': 'unit-source-v1.py', 'to': 'unit-source-v2.py',
    'old_extension_variant': 'mma8coopgridtime', 'new_extension_variant': 'mma8parallelepilogue',
    'reason': 'v1 derived the new unit but retained the old default extension variant argument',
    'cuda_unchanged': True, 'driver_unchanged': True, 'reference_tolerance_timing_unchanged': True,
    'object_or_forward_before_repair': False,
}
(run / 'source-audit-v2.json').write_text(json.dumps(new_audit, ensure_ascii=False, indent=2) + '\n')
for helper in ('inspect-build-v1.py', 'verify-synchronization-paths-v2.py'):
    text = (run / helper).read_text()
    assert text.count('source-audit-v1.json') == 1, helper
    assert text.count('source-audit-v3.json') == (1 if helper.endswith('v2.py') else 0), helper
    if helper.endswith('v2.py'):
        text = text.replace('source-audit-v3.json', 'source-audit-v2.json')
    else:
        text = text.replace('source-audit-v1.json', 'source-audit-v2.json')
    ast.parse(text, filename=helper)
    target = run / helper.replace('-v1.py', '-v2.py')
    assert not target.exists()
    target.write_text(text)
print(json.dumps({'passed': True, 'source_audit': 'source-audit-v2.json',
                  'unit_sha256': sha(path), 'cuda_sha256': new_audit['source_sha256']['cuda_sha256'],
                  'driver_sha256': new_audit['source_sha256']['driver_sha256'],
                  'updated_helpers': ['inspect-build-v2.py', 'verify-synchronization-paths-v2.py'],
                  'forward_calls': 0, 'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'candidate_created': False, 'official_peak_fraction': None, 'knowledge_uses': []}, indent=2))

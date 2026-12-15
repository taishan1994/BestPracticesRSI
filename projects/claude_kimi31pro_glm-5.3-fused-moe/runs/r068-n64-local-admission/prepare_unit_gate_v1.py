"""Materialize the reviewed numerical/cache gate for the independent N64 object."""
from pathlib import Path
import hashlib
import json

run = Path(__file__).resolve().parent
project = run.parents[1]
build_result = json.loads((run / 'build-result-v1.json').read_text())
assert build_result['compile_attempt_count'] == 1 and build_result['forward_count'] == 0
source = (project / 'runs/r061-n192-static-resource-audit/unit_n192_v1.py').read_text()
source = source.replace('r061', 'r068').replace('n192', 'n64')
start = source.index('static = json.loads(')
end = source.index('import torch\n', start)
replacement = '''build_result = json.loads((run / 'build-result-v1.json').read_text())
assert build_result['forward_count'] == 0 and build_result['compile_attempt_count'] == 1
assert build_result['timing_samples'] == 0 and build_result['candidate_created'] is False
assert build_result['official_peak_fraction'] is None
assert (run / 'resource-audit-v1.json').exists()
assert not (run / 'unit-result-v1.json').exists()

'''
source = source[:start] + replacement + source[end:]
hash_start = source.index('required_hashes = {')
hash_end = source.index('for name, expected in required_hashes.items():', hash_start)
source = source[:hash_start] + "required_hashes = build_result['source_sha256']\n" + source[hash_end:]
source = source.replace('Real N192 reference-matched boundary and cache gate; no timing.',
                        'Real N64 reference-matched boundary and cache gate; no timing.')
source = source.replace('The next experiment is preregistered in diagnosis-before.md, gate 5.',
                        'The N64 local admission experiment is preregistered in diagnosis-before.md.')
build_identity = "build_result = json.loads((run / 'build-result-v1.json').read_text())\n"
source = source.replace('required_hashes =', build_identity + 'required_hashes =', 1)
source = source.replace("static['object_sha256']", "build_result['object_sha256']")
source = source.replace("static['extension_sha256']", "build_result['extension_sha256']")
assert 'n192' not in source and 'r061' not in source
assert "for t in [1, 2, 127, 128, 129, 191, 192, 193, 511, 512, 1000, 4096, 4127]:" in source
assert 'numeric_stress_cases' in source and 'numeric_stress_context' in source
assert "'zero_negative_duplicate_inactive'" in source
assert 'parameter_version_invalidation' in source
assert 'new_weight_address_invalidation' in source
assert 'module_apply_invalidation' in source
assert 'same_model_workspace_switch' in source
assert 'torch.cuda.Event' not in source and 'elapsed_time(' not in source
assert "solution_forward_count = 0" in source
assert "assert torch.isfinite(sol_out).all().item()" in source
assert "assert ok, msg" in source
assert "'candidate_created': False, 'official_peak_fraction': None" in source
out = run / 'unit_n64_v2.py'
assert not out.exists()
out.write_text(source)
compile(source, str(out), 'exec')
print(json.dumps({'generated_unit': str(out), 'sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'source_object_identity_verified': True, 'forward_count': 0}, indent=2))

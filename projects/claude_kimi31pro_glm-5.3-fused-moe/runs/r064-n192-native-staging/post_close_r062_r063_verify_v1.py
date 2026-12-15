"""Byte-only verification of sealed R062/R063 manifests and dashboard evidence."""
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r064-n192-native-staging'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
trajectory = sha(project / 'observability/trajectory.json')
assert trajectory == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
html = (root / 'dashboard/artifacts/dashboard.html').read_text(encoding='utf-8')
report = {
    'kind': 'r062_r063_read_only_post_close_verification',
    'interactive_visual_audit_claimed': False,
    'official_trajectory_sha256': trajectory,
}
for number, run_name, input_name, iteration_id, expected_manifest_sha in [
    (62, 'r062-n192-failure-memory-staging', 'dashboard-r062-v1.json',
     'round-062-n192-memcheck-warning-poisoned-stages-01',
     'cfb1ecaf8fb817193cc254a1a4cefd829179f4013b45a9e1b5f2140857aebc8b'),
    (63, 'r063-c010-memcheck-staging-control', 'dashboard-r063-v1.json',
     'round-063-c010-memcheck-stage-control-01',
     '5a4e0c59c6b9ee769a56cad4a60ddbed79b92dbd5eca1549335aea14cb46d54d'),
]:
    source = project / 'runs' / run_name
    manifest_path = source / 'evidence-manifest-v1.json'
    assert sha(manifest_path) == expected_manifest_sha
    manifest = json.loads(manifest_path.read_text())
    assert manifest['round'] == number
    for relative, expected in manifest['files'].items():
        path = source / relative
        assert path.is_file(), str(path)
        assert path.stat().st_size == expected['bytes'], str(path)
        assert sha(path) == expected['sha256'], str(path)
    registered_path = project / 'observability/iterations' / f'{iteration_id}.json'
    input_path = source / input_name
    registered = json.loads(registered_path.read_text())
    assert registered == json.loads(input_path.read_text())
    assert registered['evidence_manifest_sha256'] == expected_manifest_sha
    assert registered['official_trajectory_sha256'] == trajectory
    assert iteration_id in html
    report[str(number)] = {
        'sealed_file_count': len(manifest['files']),
        'all_sealed_sizes_and_sha256_match': True,
        'registered_dashboard_input_sha256': sha(input_path),
        'registered_record_equals_input': True,
        'html_bytes_contain_iteration_id': True,
        'manifest_sha256': expected_manifest_sha,
    }
output = run / 'post-close-r062-r063-v1.json'
assert not output.exists()
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

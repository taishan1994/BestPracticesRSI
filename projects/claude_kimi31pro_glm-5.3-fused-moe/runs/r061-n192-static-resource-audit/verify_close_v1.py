"""Post-close local metadata check; does not mutate the sealed R061 evidence."""
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r061-n192-static-resource-audit'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = json.loads((run / 'evidence-manifest-v1.json').read_text())
input_record = json.loads((run / 'dashboard-r061-v1.json').read_text())
record_path = project / f"observability/iterations/{input_record['id']}.json"
registered = json.loads(record_path.read_text())
assert registered == input_record
assert registered['id'] == 'round-061-n192-static-pass-numeric-fail-01'
assert registered['evidence_manifest_sha256'] == sha(run / 'evidence-manifest-v1.json')
assert registered['official_trajectory_sha256'] == sha(project / 'observability/trajectory.json')
assert registered['official_peak_fraction'] is None and registered['candidate_created'] is False
assert registered['actual_n192_forward_count'] == 1
assert registered['reference_matched_pass_count'] == 0
assert registered['formal_timing_samples'] == 0 and registered['knowledge_uses'] == []
assert not (run / 'paired-timing-result-v1.json').exists()
for name, item in manifest['files'].items():
    path = run / name
    assert sha(path) == item['sha256'], name
    assert path.stat().st_size == item['bytes'], name
for evidence in registered['evidence']:
    assert (root / evidence).is_file(), evidence
html_path = root / 'dashboard/artifacts/dashboard.html'
html = html_path.read_bytes()
assert registered['id'].encode() in html
record = {
    'kind': 'r061_post_close_registration_export_validation_only',
    'registered_record': str(record_path.relative_to(root)),
    'registered_record_sha256': sha(record_path),
    'evidence_manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
    'manifest_file_entries': len(manifest['files']),
    'all_sealed_manifest_hashes_rechecked': True,
    'all_registered_evidence_paths_exist': True,
    'dashboard_export_sha256': sha(html_path),
    'dashboard_export_bytes': len(html),
    'r061_id_present_in_export_bytes': True,
    'interactive_visual_dashboard_audit_claimed': False,
    'official_trajectory_sha256_unchanged': sha(project / 'observability/trajectory.json'),
    'official_peak_fraction': None,
    'formal_timing_samples': 0,
    'paired_timing_started': False,
    'actual_n192_forward_count': 1,
    'knowledge_uses': [],
}
(run / 'post-close-validation-v1.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
